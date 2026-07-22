"""ContactGraphWM: LeWM-compatible world model over spatial patch tokens.

Mirrors the interface of jepa.JEPA (encode / predict / rollout / get_cost) so it
drops into the stable-worldmodel WorldModelPolicy + solver stack unchanged.
Differences from LeWM:
  * encode keeps PATCH tokens (last_hidden_state[:, 1:]) instead of the CLS
    token: (B, T, D) becomes (B, T, N, D).
  * predict infers a sparse interaction graph per step and runs graph-gated
    message passing (Markov in tokens; no temporal AR transformer).
  * get_cost restricts the planning cost to the predicted ancestral closure of
    goal-relevant tokens (paper Appendix B).
"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from cgwm_module import (
    GraphGatedDynamics,
    GraphPredictor,
    ancestral_closure,
    goal_relevant_tokens,
)


class ContactGraphWM(nn.Module):
    def __init__(
        self,
        encoder,
        action_encoder,
        embed_dim=192,
        act_emb_dim=192,
        dim_head=64,
        mp_rounds=3,
        mp_hidden=512,
        pool=2,
        grid_size=16,
        closure_hops=3,
        closure_frac=0.25,
        gate_kwargs=None,
    ):
        super().__init__()
        self.encoder = encoder
        self.action_encoder = action_encoder
        self.pool = pool
        eff_grid = grid_size // pool if pool > 1 else grid_size
        self.graph = GraphPredictor(
            embed_dim, act_emb_dim, dim_head=dim_head, grid_size=eff_grid,
            **(gate_kwargs or {}),
        )
        self.dynamics = GraphGatedDynamics(
            embed_dim, act_emb_dim, hidden_dim=mp_hidden, rounds=mp_rounds
        )
        self.closure_hops = closure_hops
        self.closure_frac = closure_frac

    # ------------------------------------------------------------------ #
    # encoding                                                            #
    # ------------------------------------------------------------------ #

    def _tokens(self, pixels):
        """pixels: (BT, C, H, W) -> tokens (BT, N, D) after optional pooling."""
        out = self.encoder(pixels, interpolate_pos_encoding=True)
        tok = out.last_hidden_state[:, 1:]  # drop CLS -> (BT, G*G, D)
        if self.pool > 1:
            g = int(tok.size(1) ** 0.5)
            tok = rearrange(tok, "b (h w) d -> b d h w", h=g, w=g)
            tok = F.avg_pool2d(tok, self.pool)
            tok = rearrange(tok, "b d h w -> b (h w) d")
        return tok

    def encode(self, info):
        """info: dict with 'pixels' (B, T, C, H, W) [+ 'action' (B, T, A)].
        Adds info['emb'] = (B, T, N, D) and info['act_emb'] = (B, T, A_emb)."""
        pixels = info["pixels"].float()
        b = pixels.size(0)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        tok = self._tokens(pixels)
        info["emb"] = rearrange(tok, "(b t) n d -> b t n d", b=b)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    # ------------------------------------------------------------------ #
    # one-step prediction                                                 #
    # ------------------------------------------------------------------ #

    def predict(self, emb, act_emb, return_graph=False):
        """emb: (B, T, N, D); act_emb: (B, T, A_emb).
        Predicts tokens at t+1 for every t independently (Markov)."""
        B, T = emb.shape[:2]
        tok = rearrange(emb, "b t n d -> (b t) n d")
        act = rearrange(act_emb, "b t a -> (b t) a")
        adj, l0 = self.graph(tok, act)
        nxt = self.dynamics(tok, adj, act)
        nxt = rearrange(nxt, "(b t) n d -> b t n d", b=B)
        if return_graph:
            adj = rearrange(adj, "(b t) i j -> b t i j", b=B)
            l0 = rearrange(l0, "(b t) i j -> b t i j", b=B)
            return nxt, adj, l0
        return nxt

    # ------------------------------------------------------------------ #
    # planning interface (stable-worldmodel)                              #
    # ------------------------------------------------------------------ #

    def rollout(self, info, action_sequence, history_size: int = 1):
        """pixels: (B, S, T0, C, H, W); action_sequence: (B, S, T, A).
        Autoregressive Markov rollout; stores predicted embs and final graph."""
        assert "pixels" in info
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init["action"] = act0[:, 0]
        _init = self.encode(_init)
        # last observed frame's tokens, tiled over the S action samples
        tok = _init["emb"][:, -1]  # (B, N, D)
        tok = tok.unsqueeze(1).expand(B, S, *tok.shape[1:])
        tok = rearrange(tok, "b s n d -> (b s) n d").clone()

        acts = torch.cat([act0[:, :, -1:], act_future], dim=2)  # (B,S,n+1,A)
        acts = rearrange(acts, "b s t a -> (b s) t a")

        preds, graphs = [], []
        for t in range(n_steps + 1):
            act_emb = self.action_encoder(acts[:, t : t + 1])[:, 0]
            adj, _ = self.graph(tok, act_emb)
            tok = self.dynamics(tok, adj, act_emb)
            preds.append(tok)
            graphs.append(adj)

        pred = torch.stack(preds, dim=1)  # (BS, n+1, N, D)
        info["predicted_emb"] = rearrange(pred, "(b s) t n d -> b s t n d", b=B)
        info["predicted_adj"] = rearrange(
            torch.stack(graphs, 1), "(b s) t i j -> b s t i j", b=B
        )
        return info

    def criterion(self, info_dict):
        """Closure-restricted goal cost (Appendix B): distance between final
        predicted tokens and goal tokens on the planning-relevant set only."""
        pred = info_dict["predicted_emb"][:, :, -1]      # (B, S, N, D)
        goal = info_dict["goal_emb"][:, -1]              # (B, N, D): last goal frame
        cur = info_dict["cur_emb"]                       # (B, N, D)
        adj = info_dict["predicted_adj"][:, :, -1]       # (B, S, N, N)

        reward_mask = goal_relevant_tokens(cur, goal, frac=self.closure_frac)
        B, S = pred.shape[:2]
        mask = ancestral_closure(
            rearrange(adj, "b s i j -> (b s) i j"),
            reward_mask.repeat_interleave(S, dim=0),
            hops=self.closure_hops,
        )
        mask = rearrange(mask, "(b s) n -> b s n", b=B).float().unsqueeze(-1)
        goal = goal.unsqueeze(1)  # broadcast over S
        cost = ((pred - goal).pow(2) * mask).sum(dim=(2, 3))  # (B, S)
        return cost

    def get_cost(self, info_dict, action_candidates):
        assert "goal" in info_dict
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in list(info_dict):
            if k.startswith("goal_"):
                goal[k[len("goal_"):]] = goal.pop(k)
        goal.pop("action", None)
        goal = self.encode(goal)
        info_dict["goal_emb"] = goal["emb"]

        cur = {k: v[:, 0] for k, v in info_dict.items()
               if torch.is_tensor(v) and not k.startswith("goal")}
        cur = self.encode(dict(pixels=cur["pixels"]))
        info_dict["cur_emb"] = cur["emb"][:, -1]

        info_dict = self.rollout(info_dict, action_candidates)
        return self.criterion(info_dict)
