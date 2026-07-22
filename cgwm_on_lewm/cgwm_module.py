"""ContactGraphWM modules: sparse interaction-graph prediction and
graph-gated token dynamics, built to plug into the LeWorldModel (le-wm)
codebase (Maes et al., 2026).

Paper mapping (ContactGraphWM, Sections 4-5):
  - GraphPredictor        -> Eq. (4)-(5): bilinear logits + hard-concrete gates
  - GraphGatedDynamics    -> Eq. (6): message passing gated by the adjacency
  - sparsity_loss         -> Eq. (8): expected-L0 penalty (Louizos et al., 2018)
  - temporal_loss         -> Eq. (9): graph smoothness across time
LeWM's SIGReg (module.SIGReg) replaces the frozen-encoder assumption: it
prevents collapse of end-to-end-trained token embeddings, so the whole model
remains trainable from pixels with the same two-hyperparameter recipe.
"""

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

# ---------------------------------------------------------------------------
# Hard-concrete gates (Louizos et al., 2018): reparameterizable Bernoulli
# relaxation with exact zeros, so most edges are *identically* zero.
# ---------------------------------------------------------------------------


class HardConcreteGate(nn.Module):
    """Element-wise hard-concrete gate over a logits tensor.

    forward(logits) -> (gate in [0,1] with exact zeros, expected_l0 per element)
    """

    def __init__(self, temperature: float = 2.0 / 3.0, gamma: float = -0.1, zeta: float = 1.1):
        super().__init__()
        assert gamma < 0.0 < 1.0 < zeta
        self.temperature = temperature
        self.gamma = gamma
        self.zeta = zeta
        # constant appearing in the closed-form P[gate > 0]
        self._l0_shift = temperature * math.log(-gamma / zeta)

    def forward(self, logits: torch.Tensor):
        if self.training:
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            noise = torch.log(u) - torch.log1p(-u)  # Logistic(0,1)
            s = torch.sigmoid((logits + noise) / self.temperature)
        else:
            s = torch.sigmoid(logits / self.temperature)
        s_bar = s * (self.zeta - self.gamma) + self.gamma
        gate = s_bar.clamp(0.0, 1.0)
        expected_l0 = torch.sigmoid(logits - self._l0_shift)
        return gate, expected_l0


# ---------------------------------------------------------------------------
# Graph predictor: action-conditioned pairwise logits -> sparse adjacency.
# NOTE: no row-wise softmax anywhere (see paper, Remark on dense attention).
# ---------------------------------------------------------------------------


class GraphPredictor(nn.Module):
    """Predicts a sparse, directed adjacency A in [0,1]^{N x N} over tokens.

    tokens: (B, N, D); act_emb: (B, A) -> gates: (B, N, N), l0: (B, N, N)
    """

    def __init__(self, dim, act_dim, dim_head=64, grid_size=None, bias_init=-2.0,
                 temperature=2.0 / 3.0, gamma=-0.1, zeta=1.1):
        super().__init__()
        self.dim_head = dim_head
        self.norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim + act_dim, dim_head)
        self.to_k = nn.Linear(dim + act_dim, dim_head)
        # negative bias => graphs start near-empty; edges must earn their keep
        self.logit_bias = nn.Parameter(torch.tensor(float(bias_init)))
        self.gate = HardConcreteGate(temperature, gamma, zeta)

        # relative-position bias over the patch grid (rho(i,j) in Eq. 4)
        self.grid_size = grid_size
        if grid_size is not None:
            n_rel = (2 * grid_size - 1) ** 2
            self.rel_bias = nn.Parameter(torch.zeros(n_rel))
            coords = torch.stack(torch.meshgrid(
                torch.arange(grid_size), torch.arange(grid_size), indexing="ij"
            ), dim=-1).reshape(-1, 2)  # (N, 2)
            rel = coords[:, None, :] - coords[None, :, :] + (grid_size - 1)
            idx = rel[..., 0] * (2 * grid_size - 1) + rel[..., 1]
            self.register_buffer("rel_idx", idx, persistent=False)

    def logits(self, tokens, act_emb):
        x = self.norm(tokens)
        a = act_emb.unsqueeze(1).expand(-1, x.size(1), -1)
        q = self.to_q(torch.cat([x, a], dim=-1))
        k = self.to_k(torch.cat([x, a], dim=-1))
        logits = torch.einsum("bid,bjd->bij", q, k) / math.sqrt(self.dim_head)
        logits = logits + self.logit_bias
        if self.grid_size is not None and tokens.size(1) == self.rel_idx.size(0):
            logits = logits + self.rel_bias[self.rel_idx]
        return logits

    def forward(self, tokens, act_emb):
        logits = self.logits(tokens, act_emb)
        gate, expected_l0 = self.gate(logits)
        # no self-edges in A; self-information enters through the residual path
        eye = torch.eye(tokens.size(1), device=tokens.device, dtype=torch.bool)
        gate = gate.masked_fill(eye, 0.0)
        expected_l0 = expected_l0.masked_fill(eye, 0.0)
        return gate, expected_l0


# ---------------------------------------------------------------------------
# Graph-gated dynamics: interaction network whose relational structure is the
# predicted adjacency. Isolated tokens reduce to independent per-token MLPs.
# ---------------------------------------------------------------------------


class GraphGatedDynamics(nn.Module):
    """tokens: (B, N, D), adj: (B, N, N), act_emb: (B, A) -> (B, N, D)"""

    def __init__(self, dim, act_dim, hidden_dim=512, rounds=3):
        super().__init__()
        self.rounds = rounds
        self.msg_val = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(rounds))
        self.update = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(2 * dim + act_dim),
                nn.Linear(2 * dim + act_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, dim),
            )
            for _ in range(rounds)
        )
        self.head = nn.Linear(dim, dim)
        nn.init.zeros_(self.head.weight)  # start as identity dynamics
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens, adj, act_emb):
        h = tokens
        a = act_emb.unsqueeze(1).expand(-1, tokens.size(1), -1)
        for val, upd in zip(self.msg_val, self.update):
            # m_j = sum_i A(i, j) W h_i   (adj[b, i, j] = edge i -> j)
            m = torch.einsum("bij,bid->bjd", adj, val(h))
            h = h + upd(torch.cat([h, m, a], dim=-1))
        return tokens + self.head(h)  # residual: predict token *change*


# ---------------------------------------------------------------------------
# Losses (Eqs. 8-9)
# ---------------------------------------------------------------------------


def sparsity_loss(expected_l0: torch.Tensor) -> torch.Tensor:
    """Mean expected number of active edges per possible edge (Eq. 8)."""
    return expected_l0.mean()


def temporal_loss(adj_seq: torch.Tensor) -> torch.Tensor:
    """adj_seq: (B, T, N, N); penalize frame-to-frame graph change (Eq. 9)."""
    if adj_seq.size(1) < 2:
        return adj_seq.new_zeros(())
    return (adj_seq[:, 1:] - adj_seq[:, :-1]).pow(2).mean()


def goal_relevant_tokens(cur_tokens, goal_tokens, frac=0.25):
    """Estimate V_R as the tokens that differ most between current and goal
    observations (paper Sec. 4.3, goal-conditioned setting).
    cur/goal: (B, N, D) -> boolean mask (B, N)."""
    diff = (cur_tokens - goal_tokens).pow(2).sum(-1)  # (B, N)
    k = max(1, int(frac * diff.size(1)))
    thresh = diff.topk(k, dim=1).values[:, -1:]
    return diff >= thresh


def ancestral_closure(adj: torch.Tensor, reward_mask: torch.Tensor, hops: int = 3):
    """Tokens with a directed path into the reward set within `hops` steps
    (Def. 2). adj: (B, N, N) with adj[b, i, j] = i -> j; reward_mask: (B, N).
    Returns boolean mask (B, N)."""
    closure = reward_mask.float()
    a = (adj > 0).float()
    for _ in range(hops):
        # i is added if any edge i -> j lands on a current member j
        parents = torch.einsum("bij,bj->bi", a, closure).clamp(max=1.0)
        closure = torch.maximum(closure, parents)
    return closure > 0.5
