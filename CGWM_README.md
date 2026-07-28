# ContactGraphWM on LeWorldModel

ContactGraphWM (sparse causal interaction graphs over patch tokens),
integrated into the le-wm codebase (Maes et al., 2026). All files live at
the repo root / main config tree alongside their LeWM counterparts.

## Files
- `cgwm_module.py` — HardConcreteGate, GraphPredictor (Eq. 4-5),
  GraphGatedDynamics (Eq. 6), sparsity/temporal losses (Eq. 8-9),
  ancestral-closure utilities (Def. 2 / Appendix B)
- `cgwm.py` — ContactGraphWM model; same encode/predict/rollout/get_cost
  interface as `jepa.JEPA`, so stable-worldmodel's WorldModelPolicy,
  CEM/Adam solvers, and eval.py work unchanged
- `train_cgwm.py` — training entry point (mirror of train.py)
- `config/train/cgwm.yaml`, `config/train/model/cgwm.yaml`
- `tests/test_cgwm.py` — CPU-only unit tests incl. a synthetic
  ground-truth-graph recovery test (run: `pytest tests/ -x -q`)

## Design choices vs. the paper
- Encoder is LeWM's from-scratch ViT-tiny/14 trained END-TO-END, with SIGReg
  applied to patch tokens playing the anti-collapse role of the paper's
  frozen-DINO default. To reproduce the paper's exact instantiation, swap the
  encoder for frozen DINOv2 in `config/train/model/cgwm.yaml` and drop SIGReg.
- Tokens are 2x2-avg-pooled (16x16 -> 8x8 = 64 graph nodes) for O(N^2) edge
  scoring; set `pool: 1` for full patch resolution.
- Temporal context matches LeWM (`history_size: 3`). CGWM does **not** use
  LeWM's AR transformer; instead it stacks token velocities
  `[z_t; Δz_t; Δz_{t-1}]` (paper Assumption 1) and projects back to `embed_dim`
  before the graph predictor / gated dynamics.

## Run
    # same environment as LeWM: uv pip install stable-worldmodel[train,env]
    pytest tests/ -x -q
    python train_cgwm.py data=pusht                     # train
    python train_cgwm.py data=pusht loss.sparse.weight=1e-2   # lambda_1 sweep
Evaluation reuses eval.py with `policy=cgwm` after training (same checkpoint
callback and naming convention as LeWM).
