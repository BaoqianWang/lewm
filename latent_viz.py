"""Capture LeWM latent CEM rollouts and render them as 2D trajectory panels."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from stable_worldmodel.plot import save_panel_videos
from stable_worldmodel.policy import WorldModelPolicy
from stable_worldmodel.world.world import (
    World,
    _apply_callables,
    _extract_init_goal,
)


def _fit_pca_2d(points: np.ndarray):
    """Return (mean, components (2,D)) for a (N,D) point cloud."""
    mean = points.mean(axis=0)
    x = points - mean
    # economy SVD
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    comps = vt[:2]
    if comps.shape[0] == 1:
        pad = np.zeros_like(comps)
        comps = np.concatenate([comps, pad], axis=0)
    return mean, comps


def _project(points: np.ndarray, mean: np.ndarray, comps: np.ndarray):
    return (points - mean) @ comps.T


def render_latent_trajectory(
    pred_emb: np.ndarray,
    goal_emb: np.ndarray | None,
    size: int = 224,
    pca_state: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Render predicted latent trajectory as a 2D PCA plot image.

    Args:
        pred_emb: ``(T, D)`` predicted embeddings over the plan horizon.
        goal_emb: ``(D,)`` or ``(Tg, D)`` goal embedding(s).
        size: output square image size.
        pca_state: optional ``{mean, comps}`` to reuse a shared projection.

    Returns:
        ``(image HxWx3 uint8, updated pca_state)``
    """
    from PIL import Image, ImageDraw

    pred = np.asarray(pred_emb, dtype=np.float64)
    pts = [pred]
    goal_pt = None
    if goal_emb is not None:
        g = np.asarray(goal_emb, dtype=np.float64)
        goal_pt = g if g.ndim == 1 else g[-1]
        pts.append(goal_pt[None, :])

    cloud = np.concatenate(pts, axis=0)
    if pca_state is None or "mean" not in pca_state:
        mean, comps = _fit_pca_2d(cloud)
        pca_state = {"mean": mean, "comps": comps, "_n": cloud.shape[0]}
    else:
        mean, comps = pca_state["mean"], pca_state["comps"]
        # occasionally refit for a stabler global view
        buf = pca_state.setdefault("_buf", [cloud])
        if sum(b.shape[0] for b in buf) < 2000:
            buf.append(cloud)
        if pca_state.get("_n", 0) < 64 and sum(b.shape[0] for b in buf) >= 32:
            mean, comps = _fit_pca_2d(np.concatenate(buf, axis=0))
            pca_state["mean"], pca_state["comps"] = mean, comps
            pca_state["_n"] = sum(b.shape[0] for b in buf)

    mean, comps = pca_state["mean"], pca_state["comps"]
    traj2 = _project(pred, mean, comps)
    goal2 = (
        _project(goal_pt[None, :], mean, comps)[0] if goal_pt is not None else None
    )

    all_xy = traj2 if goal2 is None else np.vstack([traj2, goal2[None, :]])
    lo = all_xy.min(axis=0)
    hi = all_xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = 0.1 * span
    lo = lo - pad
    hi = hi + pad
    span = hi - lo

    def to_pix(xy):
        u = (xy - lo) / span
        x = int(u[0] * (size - 21)) + 10
        y = int((1.0 - u[1]) * (size - 21)) + 10
        return x, y

    img = Image.new("RGB", (size, size), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, size - 9, size - 9], outline=(210, 210, 210))

    pix = [to_pix(p) for p in traj2]
    if len(pix) >= 2:
        draw.line(pix, fill=(40, 120, 255), width=2)
    for i, (x, y) in enumerate(pix):
        r = 3 if i not in (0, len(pix) - 1) else 5
        color = (
            (20, 160, 80)
            if i == 0
            else ((200, 40, 40) if i == len(pix) - 1 else (40, 120, 255))
        )
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

    if goal2 is not None:
        gx, gy = to_pix(goal2)
        s = 7
        draw.polygon(
            [(gx, gy - s), (gx + s, gy), (gx, gy + s), (gx - s, gy)],
            fill=(240, 160, 20),
        )

    return np.asarray(img, dtype=np.uint8), pca_state


class LatentWorldModelPolicy(WorldModelPolicy):
    """WorldModelPolicy that records predicted latent rollouts for the chosen plan."""

    def __init__(self, *args, viz_size: int = 224, **kwargs):
        super().__init__(*args, **kwargs)
        self.viz_size = viz_size
        self.latent_frame: dict[int, np.ndarray] = {}
        self.latent_trajs: dict[int, list] = defaultdict(list)
        self._pca_state: dict | None = None

    def get_action(self, info_dict: dict, **kwargs):
        # Replicate parent replan detection enough to know env ids, then call solver.
        prepared = self._prepare_info(info_dict)
        n_envs = self.env.num_envs

        needs_flush = prepared.pop("_needs_flush", None)
        if needs_flush is not None:
            for i in range(n_envs):
                if needs_flush[i]:
                    self._action_buffer[i].clear()
                    if self._next_init is not None:
                        self._next_init[i] = 0

        terminated = prepared.get("terminated")
        dead = (
            np.asarray(terminated, dtype=bool)
            if terminated is not None
            else np.zeros(n_envs, dtype=bool)
        )

        replan_idx = [
            i
            for i in range(n_envs)
            if len(self._action_buffer[i]) == 0 and not dead[i]
        ]

        if replan_idx:
            idx_tensor = torch.as_tensor(replan_idx, dtype=torch.long)
            sliced = {}
            for k, v in prepared.items():
                if torch.is_tensor(v):
                    sliced[k] = v[idx_tensor]
                elif isinstance(v, np.ndarray):
                    sliced[k] = v[replan_idx]
                elif isinstance(v, list):
                    sliced[k] = [v[i] for i in replan_idx]
                else:
                    sliced[k] = v

            sliced_init = (
                self._next_init[idx_tensor]
                if self._next_init is not None
                else None
            )
            outputs = self.solver(sliced, init_action=sliced_init)
            self._capture_latent(replan_idx, sliced, outputs["actions"])

            actions = outputs["actions"]
            keep_horizon = self.cfg.receding_horizon
            plan = actions[:, :keep_horizon]
            rest = actions[:, keep_horizon:]

            if self.cfg.warm_start and rest.shape[1] > 0:
                if self._next_init is None:
                    self._next_init = torch.zeros(
                        n_envs, rest.shape[1], rest.shape[2], dtype=rest.dtype
                    )
                self._next_init[idx_tensor] = rest
            elif not self.cfg.warm_start:
                self._next_init = None

            plan = plan.reshape(
                len(replan_idx), self.flatten_receding_horizon, -1
            )
            for row, env_i in enumerate(replan_idx):
                self._action_buffer[env_i].extend(plan[row])

        action_dim = self.env.single_action_space.shape[-1]
        action = torch.full((n_envs, action_dim), float("nan"))
        for i in range(n_envs):
            if not dead[i]:
                action[i] = self._action_buffer[i].popleft()

        action = action.reshape(*self.env.action_space.shape)
        action = action.float().numpy()
        if "action" in self.process:
            action = self.process["action"].inverse_transform(action)
        return action

    @torch.inference_mode()
    def _capture_latent(self, env_ids, sliced_info, actions: torch.Tensor):
        """Roll out the chosen plan in latent space and store viz + arrays."""
        model = self.solver.model
        device = next(model.parameters()).device

        info = {}
        for k, v in sliced_info.items():
            if torch.is_tensor(v):
                info[k] = v.to(device).unsqueeze(1)  # (B, S=1, ...)
            else:
                info[k] = v

        acts = actions.to(device=device, dtype=self.solver.dtype).unsqueeze(1)
        # Drop caches so encode/rollout are fresh for this plan.
        info.pop("emb", None)
        info.pop("goal_emb", None)

        _ = model.get_cost(info, acts)
        pred = info["predicted_emb"][:, 0].detach().cpu().numpy()  # (B, T, D) or (B, T, N, D)
        # Patch-token WMs (CGWM): mean-pool tokens so PCA viz stays (T, D).
        if pred.ndim == 4:
            pred = pred.mean(axis=2)
        goal = info.get("goal_emb")
        if goal is not None:
            goal = goal.detach().cpu().numpy()
            # goal_emb: (B, T, D) | (B, T, N, D) | occasionally (B, S, T, D)
            if goal.ndim == 5:
                goal = goal[:, 0]
            if goal.ndim == 4:
                # Token axis N is large (e.g. 64); sample/time axes are small.
                if goal.shape[2] > 16:
                    goal = goal.mean(axis=2)  # (B, T, N, D) -> (B, T, D)
                else:
                    goal = goal[:, 0]  # (B, S, T, D) -> (B, T, D)
            goal_last = goal[:, -1]  # (B, D)
        else:
            goal_last = [None] * pred.shape[0]

        for row, env_i in enumerate(env_ids):
            traj = pred[row]
            g = goal_last[row]
            self.latent_trajs[env_i].append(traj.copy())
            frame, self._pca_state = render_latent_trajectory(
                traj,
                g,
                size=self.viz_size,
                pca_state=self._pca_state,
            )
            self.latent_frame[env_i] = frame


class WorldWithLatentPanel(World):
    """Dataset eval that also records a latent-rollout panel in the video."""

    def _evaluate_from_dataset(
        self,
        dataset,
        episodes_idx,
        start_steps,
        goal_offset,
        eval_budget,
        callables,
        video,
        mode,
    ) -> dict:
        n = len(episodes_idx)
        assert n == self.num_envs

        init_state, goal_state, dataset_videos = _extract_init_goal(
            dataset,
            episodes_idx,
            start_steps,
            goal_offset,
        )

        self.reset(seed=init_state.get("seed"))

        if callables:
            merged = {**init_state, **goal_state}
            for i in range(n):
                env_init = {k: v[i] for k, v in merged.items()}
                _apply_callables(
                    self.envs.envs[i].unwrapped, callables, env_init
                )

        shape_prefix = self.infos["pixels"].shape[:2]
        for src, dst_prefix in [(init_state, ""), (goal_state, "")]:
            for k, v in src.items():
                key = dst_prefix + k if dst_prefix else k
                if key in self.infos or key in goal_state:
                    self.infos[key] = np.broadcast_to(
                        v[:, None, ...], shape_prefix + v.shape[1:]
                    ).copy()

        goal_snapshot = {k: self.infos[k].copy() for k in goal_state}

        results = {
            "success_rate": 0.0,
            "episode_successes": np.zeros(n, dtype=bool),
            "seeds": init_state.get("seed"),
        }
        frames: dict[int, list] = defaultdict(list) if video else None
        latent_frames: dict[int, list] = defaultdict(list) if video else None
        blank = np.full((224, 224, 3), 245, dtype=np.uint8)

        def on_step(world):
            world.infos.update(deepcopy(goal_snapshot))
            results["episode_successes"] |= world.terminateds
            if frames is not None:
                pol = world.policy
                for i in range(world.num_envs):
                    f = world.infos["pixels"][i]
                    frame = f[-1] if f.ndim > 3 else f
                    frames[i].append(np.asarray(frame).copy())
                    if hasattr(pol, "latent_frame"):
                        lat = pol.latent_frame.get(i, blank)
                        latent_frames[i].append(np.asarray(lat).copy())
                    else:
                        latent_frames[i].append(blank.copy())

        self._run(max_steps=eval_budget, mode=mode, on_step=on_step)

        results["success_rate"] = (
            float(results["episode_successes"].sum()) / n * 100.0
        )
        if frames:
            panels = {
                "agent": frames,
                "dataset": dataset_videos,
                "goal": goal_state["goal"],
                "latent": [latent_frames[i] for i in range(n)],
            }
            save_panel_videos(Path(video), panels)

            # Also dump raw latent trajectories
            out = Path(video) / "latent_rollouts"
            out.mkdir(parents=True, exist_ok=True)
            pol = self.policy
            if hasattr(pol, "latent_trajs"):
                for env_i, trajs in pol.latent_trajs.items():
                    if trajs:
                        np.save(
                            out / f"env_{env_i}.npy",
                            np.stack(trajs, axis=0),
                            allow_pickle=False,
                        )
        return results
