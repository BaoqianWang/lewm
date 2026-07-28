"""Train ContactGraphWM on top of the le-wm / stable-worldmodel stack.

Usage (same as LeWM):  python train_cgwm.py data=pusht
Objective (paper Eq. 10):  L = L_dyn + w_sig * SIGReg + w_sparse * L_sparse
                              + w_temp * L_temp
SIGReg is applied to patch tokens (flattened over the token axis) and plays
the anti-collapse role that a frozen encoder plays in the paper's default
instantiation, following LeWM's end-to-end recipe.
"""

import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from einops import rearrange
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from cgwm_module import sparsity_loss, temporal_loss
from module import SIGReg
from utils import SaveCkptCallback, get_column_normalizer, get_img_preprocessor


def cgwm_forward(self, batch, stage, cfg):
    """Encode to patch tokens, predict next tokens through the graph,
    compute prediction + SIGReg + sparsity + temporal losses."""
    n_preds = cfg.num_preds
    w = cfg.loss

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = self.model.encode(batch)

    emb = output["emb"]            # (B, T, N, D)
    act_emb = output["act_emb"]    # (B, T, A_emb)

    # Same windowing as LeWM: first history_size frames as context,
    # targets shifted by num_preds (T = history_size + num_preds).
    ctx_len = cfg.history_size
    ctx_emb = emb[:, :ctx_len]
    ctx_act = act_emb[:, :ctx_len]
    tgt_emb = emb[:, n_preds:]

    pred_emb, adj, l0 = self.model.predict(ctx_emb, ctx_act, return_graph=True)

    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()
    output["sparse_loss"] = sparsity_loss(l0)
    output["temp_loss"] = temporal_loss(adj)
    # SIGReg over tokens: treat (T*N) as the sample axis per LeWM's (T,B,D)
    flat = rearrange(emb, "b t n d -> (t n) b d")
    output["sigreg_loss"] = self.sigreg(flat)
    output["loss"] = (
        output["pred_loss"]
        + w.sigreg.weight * output["sigreg_loss"]
        + w.sparse.weight * output["sparse_loss"]
        + w.temp.weight * output["temp_loss"]
    )
    output["graph_density"] = (adj > 0).float().mean().detach()

    log = {f"{stage}/{k}": v.detach() for k, v in output.items()
           if ("loss" in k or k == "graph_density")}
    self.log_dict(log, on_step=True, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path="./config/train", config_name="cgwm")
def run(cfg):
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    # Empty string (e.g. unset compose var) must not override STABLEWM_HOME.
    cache_dir = os.environ.get("LOCAL_DATASET_DIR") or None
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size)]

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            transforms.append(get_column_normalizer(dataset, col, col))
        cfg.model.action_encoder.input_dim = (
            cfg.data.dataset.frameskip * dataset.get_dim("action")
        )

    dataset.transform = spt.data.transforms.Compose(*transforms)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )
    train = torch.utils.data.DataLoader(
        train_set, **cfg.loader, shuffle=True, drop_last=True, generator=rnd_gen
    )
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)

    world_model = hydra.utils.instantiate(cfg.model)
    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
        },
    }
    data_module = spt.data.DataModule(train=train, val=val)
    world_model = spt.Module(
        model=world_model,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        forward=partial(cgwm_forward, cfg=cfg),
        optim=optimizers,
    )

    run_id = cfg.get("subdir") or ""
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"), run_id)
    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[SaveCkptCallback(run_name=cfg.output_model_name, cfg=cfg.model, epoch_interval=1)],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )
    ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        ckpt_path=ckpt_path if ckpt_path.exists() else None,
    )
    manager()


if __name__ == "__main__":
    run()
