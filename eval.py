import os
import sys

# EGL is Linux-only; on Windows fall back to GLFW for MuJoCo rendering.
os.environ.setdefault(
    "MUJOCO_GL", "glfw" if sys.platform == "win32" else "egl"
)
import time
from pathlib import Path

# Keep local `envs/` importable after Hydra chdir's into outputs/.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
from latent_viz import LatentWorldModelPolicy, WorldWithLatentPanel
import stable_worldmodel as swm

# Registers local TwoRoom distractor envs (static corner / moving object).
import envs  # noqa: F401

def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world_kwargs = OmegaConf.to_container(cfg.world, resolve=True)
    # Optional top-level object_size (used by tworoom_exterior.yaml)
    object_size = cfg.get("object_size", None)
    init_value = world_kwargs.get("init_value")
    if object_size is not None:
        if not isinstance(init_value, dict):
            init_value = {}
            world_kwargs["init_value"] = init_value
        init_value["exterior.radius"] = [float(object_size)]
    # Hydra lists -> numpy for variation-space init_value (e.g. exterior.color)
    if isinstance(init_value, dict):
        for key, val in list(init_value.items()):
            if isinstance(val, list):
                dtype = np.uint8 if "color" in key else np.float32
                init_value[key] = np.asarray(val, dtype=dtype)
    record_latent = bool(cfg.get("record_latent_rollout", True))

    world_cls = WorldWithLatentPanel if record_latent else swm.World
    world = world_cls(**world_kwargs, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")

    if policy != "random":
        model = swm.wm.utils.load_pretrained(cfg.policy)
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy_cls = LatentWorldModelPolicy if record_latent else swm.policy.WorldModelPolicy
        policy = policy_cls(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        policy = swm.policy.RandomPolicy()

    # Unique output dir per eval config (+ object size) so runs don't overwrite.
    from hydra.core.hydra_config import HydraConfig

    try:
        run_tag = HydraConfig.get().job.config_name
    except Exception:
        run_tag = Path(cfg.output.filename).stem
    # Namespace by policy so CGWM / LeWM / etc. don't overwrite each other.
    base_path = (
        Path(swm.data.utils.get_cache_dir())
        if cfg.get("policy", "random") != "random"
        else Path(__file__).parent
    )
    policy_tag = str(cfg.get("policy", "random"))
    results_path = base_path / "eval" / policy_tag / str(run_tag)
    if object_size is not None:
        # e.g. eval/tworoom_exterior.yaml/size_20/
        size_tag = str(object_size).replace(".", "p")
        results_path = results_path / f"size_{size_tag}"
    object_speed = cfg.get("object_speed", None)
    if object_speed is not None:
        speed_tag = str(object_speed).replace(".", "p")
        results_path = results_path / f"speed_{speed_tag}"

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)
    print(f"Writing videos + results to {results_path}")

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()
    
    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
