# TwoRoom LeWM Evaluation Results

Summary of latent world-model (LeWM) closed-loop eval on TwoRoom and visual-OOD variants. Policy plans actions with CEM in latent space from checkpoint `dataset/checkpoints/tworoom/`.

**Date:** 2026-07  
**Seed:** 42  
**Device:** CUDA (`NVIDIA GeForce RTX 3050 Laptop GPU`)

---

## Machine

| Item | Value |
|------|--------|
| Laptop | HP OMEN Gaming Laptop 16t-k000 |
| OS | Microsoft Windows 11 Home (64-bit), build 10.0.26200 |
| CPU | 12th Gen Intel Core i5-12500H (12 cores / 16 threads) |
| RAM | ~16 GB |
| GPU (eval) | NVIDIA GeForce RTX 3050 Laptop GPU (~4.3 GB VRAM) |
| iGPU | Intel Iris Xe Graphics |
| Python | 3.11.4 |
| PyTorch | 2.9.1+cu128 (CUDA 12.8) |

`STABLEWM_HOME` = `le-wm/dataset`

---

## Model & policy

**Checkpoint:** `dataset/checkpoints/tworoom/` (`config.json` + `weights.pt`)

| Component | Setting |
|-----------|---------|
| World model | `stable_worldmodel.wm.lewm.LeWM` |
| Encoder | ViT-Tiny, patch 14, image size 224, not pretrained |
| Predictor | 6 layers, 16 heads, dim 192, MLP 2048, 3 frames |
| Action encoder | input dim 10 → emb 192 |
| Policy | `WorldModelPolicy` + CEM (`policy=tworoom`) |

**CEM** (`config/eval/solver/cem.yaml`):

| Param | Value |
|-------|--------|
| `num_samples` | 300 |
| `n_steps` | 30 |
| `topk` | 30 |
| `var_scale` | 1.0 |
| `device` | cuda |

**Plan / eval** (shared across runs):

| Param | Value |
|-------|--------|
| `horizon` / `receding_horizon` / `action_block` | 5 / 5 / 5 |
| `num_eval` | 50 |
| `goal_offset_steps` | 25 |
| `eval_budget` | 50 |
| `img_size` | 224 |
| `max_episode_steps` | 100 |
| Dataset goals | `tworoom` HDF5 (`proprio` / `goal_proprio`) |

Video panels: **agent** (policy) · **dataset** (expert clip) · **goal**

---

## Results overview

| Condition | Env | Distractor | Success rate | Time (s) | Output dir |
|-----------|-----|------------|--------------|----------|------------|
| Baseline | `swm/TwoRoom-v1` | — | **86%** | ~186–192 | `dataset/eval/tworoom.yaml/` |
| Exterior size 5 | `local/TwoRoomExterior-v1` | static blue square, radius 5 | **86%** | ~188 | `.../tworoom_exterior.yaml/size_5/` |
| Exterior size 20 | same | radius 20 | **86%** | ~192 | `.../size_20/` |
| Exterior size 30 | same | radius 30 | **84%** | ~190 | `.../size_30/` |
| Moving size 20, speed 3 | `local/TwoRoomMovingObject-v1` | sliding blue square | **86%** | ~187 | `.../tworoom_moving.yaml/size_20/speed_3/` |

Distractors are **visual-only** (no collision with the agent). Corner / column: `exterior.corner: 0` (left-top / left column).

Configs:

- `config/eval/tworoom.yaml`
- `config/eval/tworoom_exterior.yaml` (`object_size` CLI → radius)
- `config/eval/tworoom_moving.yaml` (`object_size`, `object_speed`)

Example commands:

```bash
python eval.py --config-name=tworoom.yaml policy=tworoom
python eval.py --config-name=tworoom_exterior.yaml policy=tworoom object_size=20
python eval.py --config-name=tworoom_moving.yaml policy=tworoom object_size=20 object_speed=3
```

---

## Demo videos

Paths are relative to this file (`le-wm/`). Open the `.mp4` files in a player, or preview this markdown where local video is supported.

### 1. Baseline TwoRoom (86%)

Success (`env_0`) and failure (`env_1`):

<video src="dataset/eval/tworoom.yaml/env_0.mp4" controls width="720"></video>

[env_0.mp4 (success)](dataset/eval/tworoom.yaml/env_0.mp4) · [env_1.mp4 (fail)](dataset/eval/tworoom.yaml/env_1.mp4)

<video src="dataset/eval/tworoom.yaml/env_1.mp4" controls width="720"></video>

### 2. Exterior distractor — size 20 (86%)

Static blue square in left-top corner, larger than training scale:

<video src="dataset/eval/tworoom_exterior.yaml/size_20/env_0.mp4" controls width="720"></video>

[env_0.mp4](dataset/eval/tworoom_exterior.yaml/size_20/env_0.mp4) · [env_1.mp4](dataset/eval/tworoom_exterior.yaml/size_20/env_1.mp4)

<video src="dataset/eval/tworoom_exterior.yaml/size_20/env_1.mp4" controls width="720"></video>

### 3. Exterior distractor — size 30 (84%)

Largest static distractor; success rate dips slightly (episode 39 flips vs baseline):

<video src="dataset/eval/tworoom_exterior.yaml/size_30/env_0.mp4" controls width="720"></video>

[env_0.mp4](dataset/eval/tworoom_exterior.yaml/size_30/env_0.mp4) · [env_2.mp4](dataset/eval/tworoom_exterior.yaml/size_30/env_2.mp4)

<video src="dataset/eval/tworoom_exterior.yaml/size_30/env_2.mp4" controls width="720"></video>

### 4. Moving distractor — size 20, speed 3 (86%)

Blue square slides top↔bottom in the left room column:

<video src="dataset/eval/tworoom_moving.yaml/size_20/speed_3/env_0.mp4" controls width="720"></video>

[env_0.mp4](dataset/eval/tworoom_moving.yaml/size_20/speed_3/env_0.mp4) · [env_1.mp4](dataset/eval/tworoom_moving.yaml/size_20/speed_3/env_1.mp4) · [env_3.mp4](dataset/eval/tworoom_moving.yaml/size_20/speed_3/env_3.mp4)

<video src="dataset/eval/tworoom_moving.yaml/size_20/speed_3/env_1.mp4" controls width="720"></video>

<video src="dataset/eval/tworoom_moving.yaml/size_20/speed_3/env_3.mp4" controls width="720"></video>

---

## Notes

- Success is nearly unchanged under these visual distractors (86% → 84% only at radius 30), consistent with visual-only OOD that does not change dynamics or proprio goals.
- Full per-episode bitmasks are in each folder’s `*_results.txt`.
- Latent rollout panel / `.npy` dumps are optional via `record_latent_rollout` (see `latent_viz.py`); demos above are from the three-panel agent / dataset / goal recordings.
