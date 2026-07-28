"""Tests for ContactGraphWM. Run:  pytest tests/ -x -q
CPU-only, no dataset or stable-* dependencies (mock encoder)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cgwm import ContactGraphWM
from cgwm_module import (
    GraphGatedDynamics,
    GraphPredictor,
    HardConcreteGate,
    ancestral_closure,
    sparsity_loss,
    temporal_loss,
)

torch.manual_seed(0)
B, N, D, A = 4, 16, 32, 24
GRID = 4  # 4x4 = 16 tokens


class MockViT(nn.Module):
    """Mimics the HF ViT interface used by JEPA/ContactGraphWM.encode."""

    def __init__(self, dim=D, grid=8):  # 8x8 patches pre-pool
        super().__init__()
        self.grid = grid
        self.proj = nn.Conv2d(3, dim, kernel_size=4, stride=4)

    def forward(self, pixels, interpolate_pos_encoding=True):
        f = self.proj(torch.nn.functional.adaptive_avg_pool2d(pixels, self.grid * 4))
        tok = f.flatten(2).transpose(1, 2)  # (B, grid*grid, D)
        cls = tok.mean(1, keepdim=True)
        return SimpleNamespace(last_hidden_state=torch.cat([cls, tok], dim=1))


class MockActionEncoder(nn.Module):
    def __init__(self, act_dim=2, emb=A):
        super().__init__()
        self.net = nn.Linear(act_dim, emb)

    def forward(self, action):  # (B, T, act_dim) -> (B, T, emb)
        return self.net(action.float())


def make_model(pool=2, history_size=3):
    return ContactGraphWM(
        encoder=MockViT(),
        action_encoder=MockActionEncoder(),
        embed_dim=D,
        act_emb_dim=A,
        dim_head=16,
        mp_rounds=2,
        mp_hidden=64,
        pool=pool,
        grid_size=8,
        history_size=history_size,
    )


# --------------------------------------------------------------------- #
# components
# --------------------------------------------------------------------- #

def test_hard_concrete_produces_exact_zeros_and_ones_range():
    gate = HardConcreteGate()
    gate.train()
    g, l0 = gate(torch.randn(1000) - 2.0)
    assert (g == 0).float().mean() > 0.2, "expected a mass of exact zeros"
    assert g.min() >= 0 and g.max() <= 1
    assert l0.min() >= 0 and l0.max() <= 1


def test_eval_gate_is_deterministic():
    gate = HardConcreteGate().eval()
    x = torch.randn(64)
    g1, _ = gate(x)
    g2, _ = gate(x)
    assert torch.equal(g1, g2)


def test_graph_predictor_shapes_no_self_edges():
    gp = GraphPredictor(D, A, dim_head=16, grid_size=GRID)
    adj, l0 = gp(torch.randn(B, N, D), torch.randn(B, A))
    assert adj.shape == (B, N, N) and l0.shape == (B, N, N)
    assert adj.diagonal(dim1=1, dim2=2).abs().max() == 0


def test_dynamics_isolated_token_is_unaffected_by_others():
    """Zero rows/cols for token 0 => its prediction ignores all other tokens."""
    dyn = GraphGatedDynamics(D, A, hidden_dim=64, rounds=2).eval()
    adj = torch.rand(B, N, N)
    adj[:, 0, :] = 0.0
    adj[:, :, 0] = 0.0
    tok = torch.randn(B, N, D)
    act = torch.randn(B, A)
    out1 = dyn(tok, adj, act)
    tok2 = tok.clone()
    tok2[:, 1:] = torch.randn(B, N - 1, D)  # scramble everything else
    adj2 = adj.clone()
    out2 = dyn(tok2, adj2, act)
    assert torch.allclose(out1[:, 0], out2[:, 0], atol=1e-5)


def test_losses():
    assert sparsity_loss(torch.rand(B, N, N)) > 0
    seq = torch.rand(B, 3, N, N)
    assert temporal_loss(seq) > 0
    assert temporal_loss(seq[:, :1]) == 0


def test_ancestral_closure():
    adj = torch.zeros(1, 4, 4)
    adj[0, 0, 1] = 1.0  # 0 -> 1
    adj[0, 1, 2] = 1.0  # 1 -> 2
    reward = torch.tensor([[False, False, True, False]])  # V_R = {2}
    mask = ancestral_closure(adj, reward, hops=3)[0]
    assert mask.tolist() == [True, True, True, False], "3 is isolated; 0,1 are ancestors"


# --------------------------------------------------------------------- #
# full model
# --------------------------------------------------------------------- #

def test_encode_predict_shapes_and_grads():
    m = make_model(history_size=3)
    m.train()
    # T = history_size + num_preds = 4, matching LeWM data window
    info = {"pixels": torch.randn(B, 4, 3, 32, 32), "action": torch.randn(B, 4, 2)}
    info = m.encode(info)
    assert info["emb"].shape == (B, 4, 16, D)  # 8x8 pooled by 2 -> 4x4 = 16
    ctx, tgt = info["emb"][:, :3], info["emb"][:, 1:]
    pred, adj, l0 = m.predict(ctx, info["act_emb"][:, :3], return_graph=True)
    assert pred.shape == (B, 3, 16, D)
    assert adj.shape == (B, 3, 16, 16)
    loss = (pred - tgt).pow(2).mean() + l0.mean()
    loss.backward()
    grads = [p.grad for p in m.graph.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads), "graph logits must receive gradient"
    # history_proj must also receive gradient when history_size > 1
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in m.history_proj.parameters()
    )


def test_history_size_1_still_works():
    m = make_model(history_size=1)
    info = {"pixels": torch.randn(B, 2, 3, 32, 32), "action": torch.randn(B, 2, 2)}
    info = m.encode(info)
    pred = m.predict(info["emb"][:, :1], info["act_emb"][:, :1])
    assert pred.shape == (B, 1, 16, D)


def test_rollout_and_get_cost_interface():
    m = make_model(history_size=3).eval()
    Bp, S, H, T = 2, 3, 3, 6  # H matches history_size like LeWM
    info = {
        "pixels": torch.randn(Bp, 1, H, 3, 32, 32),
        "goal": torch.randn(Bp, 1, H, 3, 32, 32),
        "action": torch.zeros(Bp, 1, H, 2),
    }
    acts = torch.randn(Bp, S, T, 2)
    with torch.no_grad():
        cost = m.get_cost(info, acts)
    assert cost.shape == (Bp, S)
    assert torch.isfinite(cost).all()
    assert (cost >= 0).all()


def test_distractor_isolation_training_dynamic():
    """Synthetic system with known ground-truth graph: within block A, a chain
    coupling z_{t+1}^j = 0.5 z_t^j + z_t^{j-1} (true edges j-1 -> j); block B
    tokens decay independently (dynamically isolated, Def. 3). After training
    with the sparsity penalty, true chain edges must carry far more mass than
    (a) other within-A pairs, and (b) any edge touching block B (Prop. 2)."""
    torch.manual_seed(1)
    n, d, a = 8, 16, 8
    half = n // 2
    gp = GraphPredictor(d, a, dim_head=16, grid_size=None, bias_init=0.0)
    dyn = GraphGatedDynamics(d, a, hidden_dim=64, rounds=1)
    opt = torch.optim.Adam(list(gp.parameters()) + list(dyn.parameters()), lr=3e-3)

    pos = torch.randn(n, d) * 2.0  # fixed per-token identity (like ViT pos-emb)
    for _ in range(800):
        tok = pos + torch.randn(64, n, d)
        act = torch.randn(64, a)
        nxt = tok.clone()
        nxt[:, 1:half] = 0.5 * tok[:, 1:half] + tok[:, : half - 1]  # chain in A
        nxt[:, 0] = 0.5 * tok[:, 0]
        nxt[:, half:] = 0.9 * tok[:, half:]  # isolated block B
        adj, l0 = gp(tok, act)
        pred = dyn(tok, adj, act)
        loss = (pred - nxt).pow(2).mean() + 0.02 * l0.mean()
        opt.zero_grad(); loss.backward(); opt.step()

    gp.eval()
    with torch.no_grad():
        adj, _ = gp(pos + torch.randn(256, n, d), torch.randn(256, a))
    adj = adj.mean(0)  # (n, n), adj[i, j] = edge i -> j
    chain = torch.stack([adj[j - 1, j] for j in range(1, half)]).mean()
    touching_B = torch.cat([adj[half:, :].flatten(), adj[:, half:].flatten()]).mean()
    non_edges_A = (adj[:half, :half].sum() - chain * (half - 1)) / (half * half - (half - 1))
    assert chain > 2 * touching_B, f"chain={chain:.3f} touching_B={touching_B:.3f}"
    assert chain > 2 * non_edges_A, f"chain={chain:.3f} non_edges_A={non_edges_A:.3f}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-x", "-q"]))
