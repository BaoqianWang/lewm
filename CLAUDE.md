# ContactGraphWM

Research code for the paper in `paper/main.tex`. The paper is the spec: equation and
section numbers below refer to it. Read it before making architectural decisions.

## What we're building
A latent world model over frozen DINOv2 patch tokens that (1) predicts a sparse,
directed, per-timestep interaction graph (hard-concrete gates, Eq. 5 — NOT softmax
attention), (2) gates message passing on that graph (Eq. 6), and (3) trains with
L_dyn + λ1·L_sparse + λ2·L_temp + λ3·L_rew (Eqs. 7–10). Planning is MPPI with cost
restricted to the predicted closure (Appendix B).

## Environment
- Python 3.11, PyTorch >= 2.3, CUDA. Activate with: `conda activate [cgwm]`
- Install: `pip install -e ".[dev]"`
- GPUs: use only `CUDA_VISIBLE_DEVICES=[0,1]`. Never launch on other GPUs.
- Experiment tracking: wandb project `[contactgraphwm]`. Log every training run.

## Commands
- Tests: `pytest tests/ -x -q` (must pass before any training launch)
- Smoke test (overfit 10 trajectories, ~5 min): `python scripts/smoke_train.py`
- Full training: `python scripts/train.py --config configs/pusht_distract.yaml`
- Eval + graph metrics: `python scripts/eval.py --ckpt <path>`
- Lint/format: `ruff check . && ruff format .`

## Layout
- `cgwm/` — model code (encoder wrapper, graph predictor, dynamics, losses, planner)
- `envs/` — Push-T-Distract + contact-export (Appendix C); Meta-World wrappers
- `configs/` — one YAML per experiment; defaults = Appendix D hyperparameters
- `scripts/` — train / eval / plotting entry points
- `paper/` — LaTeX source. Only edit result tables when filling in real numbers.
- `docs/experiments.md` — running log of launched runs and outcomes; append, don't rewrite

## Rules
- DINOv2 stays frozen. Never add gradient flow through the encoder.
- Never use row-wise softmax in the graph predictor; edges are independent
  hard-concrete gates with exact zeros (Louizos et al. parameterization).
- Ground-truth contacts and instance masks are EVALUATION ONLY. Any use of them in
  a training loss is a bug — flag it, don't ship it.
- Before any multi-hour training launch: run tests + smoke test, then ask me.
- Checkpoints go to `runs/` (gitignored). Never commit checkpoints, wandb dirs, or data.
- Every result number reported to me must come from a logged run; never estimate
  or fill placeholder table entries with invented values.
- Seeds: default 5 seeds (0–4) for any table-bound result; report mean ± std.
- Keep diffs small and reviewed; no drive-by refactors during experiment work.
