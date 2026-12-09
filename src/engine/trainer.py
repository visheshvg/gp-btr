"""Shared training loop for every model."""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import DataConfig, ISIC2018, build_train_dataset
from src.losses.seg_losses import SegLoss, heteroscedastic_band_loss, sdt_loss
from src.models.registry import build_model, model_summary
from src.utils.common import (
    AverageMeter, PROJECT_ROOT, count_parameters, env_fingerprint, get_logger,
    save_json, seed_everything, worker_init_fn,
)
from src.utils.metrics import compute_all


@dataclass
class TrainConfig:
    model: str = "unet_r34"
    run_name: str = ""
    seed: int = 1337
    epochs: int = 100
    max_steps: int | None = None
    batch_size: int = 12
    lr: float = 3e-4
    encoder_lr_mult: float = 0.1  # pretrained encoders want a gentler LR
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    amp: bool = True
    grad_clip: float = 1.0
    num_workers: int = 8
    ema_decay: float = 0.999
    pretrained: bool = True
    deterministic: bool = False
    # loss weights
    w_seg: float = 1.0
    w_coarse: float = 0.4  # deep supervision on the pre-PFM head
    w_sdt: float = 0.5
    w_point: float = 1.0
    w_boundary: float = 0.0
    boundary_step: float = 0.01
    reliability_reg: float = 1.0
    # data
    data: DataConfig = field(default_factory=DataConfig)
    model_overrides: dict = field(default_factory=dict)
    # eval
    eval_every: int = 1
    save_dir: str = "experiments"
    checkpoint_every: int = 5
    resume: bool = True


class EMA:
    """Exponential moving average of the weights."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for s, m in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if s.dtype.is_floating_point:
                s.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                s.copy_(m)


def build_optimizer(model, cfg: TrainConfig):
    enc, rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (enc if "encoder" in n else rest).append(p)
    groups = [
        {"params": enc, "lr": cfg.lr * cfg.encoder_lr_mult},
        {"params": rest, "lr": cfg.lr},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def cosine_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))


def compute_loss(out: dict, batch: dict, cfg: TrainConfig, seg_loss: SegLoss, epoch: int = 0) -> tuple:
    mask = batch["mask"]
    logs = {}
    loss = cfg.w_seg * seg_loss(out["logits"], mask)
    logs["l_seg"] = float(loss.detach())

    if "aux_logits" in out:
        # deep supervision of a baseline's extra heads (EMCAD), same loss as the main output
        la = sum(seg_loss(a, mask) for a in out["aux_logits"])
        loss = loss + la
        logs["l_aux"] = float(la.detach())

    if "extra_loss" in out:
        # extra loss of a baseline that needs the mask (CTO boundary term)
        le = out["extra_loss"](mask)
        loss = loss + le
        logs["l_extra"] = float(le.detach())

    if "logits_coarse" in out and "logits_pfm" in out:
        # supervising the coarse head keeps it usable, PFM pools from its confident regions
        lc = seg_loss(out["logits_coarse"], mask)
        loss = loss + cfg.w_coarse * lc
        logs["l_coarse"] = float(lc.detach())

    if "sdt" in out and "sdt" in batch:
        ls = sdt_loss(out["sdt"], batch["sdt"])
        if "sdt_coarse" in out and "sdt_pfm" in out:
            ls = ls + cfg.w_coarse * sdt_loss(out["sdt_coarse"], batch["sdt"])
        loss = loss + cfg.w_sdt * ls
        logs["l_sdt"] = float(ls.detach())

    if "points" in out:
        from src.models.bandseg import point_sample

        pts = out["points"]
        tgt = point_sample(mask, pts)[:, 0]  # (B,N) in [0,1]
        pl = out["point_logits"]
        if out.get("point_logvar") is not None:
            is_synth = batch["provenance"].to(pl.device) if "provenance" in batch else None
            lp, gate = heteroscedastic_band_loss(
                pl, tgt, out["point_logvar"], cfg.reliability_reg, is_synth
            )
            logs["gate"] = float(gate)
        else:
            lp = F.binary_cross_entropy_with_logits(pl, tgt)
        loss = loss + cfg.w_point * lp
        logs["l_point"] = float(lp.detach())
        logs["delta_abs"] = float(out["point_delta"].abs().mean().detach())

    if cfg.w_boundary > 0:
        phi = -batch["sdt"].unsqueeze(1) * cfg.data.sdt_clip
        lb = (torch.sigmoid(out["logits"]) * phi).mean()
        a = min(cfg.w_boundary, cfg.boundary_step * (epoch + 1))
        loss = (1.0 - a) * loss + a * lb
        logs["l_bnd"] = float(lb.detach())
        logs["a_bnd"] = a

    logs["loss"] = float(loss.detach())
    return loss, logs


@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5, surface: bool = True) -> dict:
    model.eval()
    rows = []
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img)
        prob = torch.sigmoid(out["logits"].float()).cpu().numpy()[:, 0]
        gt = batch["mask"].numpy()[:, 0].astype(bool)
        for p, g, iid in zip(prob, gt, batch["image_id"]):
            m = compute_all(p >= threshold, g, surface=surface)
            m["image_id"] = iid
            rows.append(m)
    keys = [k for k in rows[0] if k != "image_id"]
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    agg["n"] = len(rows)
    return {"aggregate": agg, "per_image": rows}


def train(cfg: TrainConfig) -> dict:
    run_name = cfg.run_name or f"{cfg.model}_s{cfg.seed}"
    out_dir = PROJECT_ROOT / cfg.save_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(run_name, out_dir / "train.log")
    seed_everything(cfg.seed, cfg.deterministic)
    device = "cuda"

    save_json({"config": asdict(cfg), "env": env_fingerprint()}, out_dir / "config.json")

    train_ds = build_train_dataset(cfg.data)
    val_cfg = DataConfig(**{**asdict(cfg.data), "return_sdt": False})
    val_ds = ISIC2018("val", val_cfg, train=False)
    log.info(f"train={len(train_ds)} val={len(val_ds)} model={cfg.model} seed={cfg.seed}")

    train_ld = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
                          persistent_workers=cfg.num_workers > 0, worker_init_fn=worker_init_fn)
    val_ld = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=max(cfg.num_workers // 2, 2), pin_memory=True)

    model = build_model(cfg.model, pretrained=cfg.pretrained,
                        img_size=cfg.data.img_size, **cfg.model_overrides).to(device)
    log.info(f"params: {count_parameters(model)}")
    opt = build_optimizer(model, cfg)
    seg_loss = SegLoss()
    ema = EMA(model, cfg.ema_decay) if cfg.ema_decay > 0 else None
    # bfloat16 needs no loss scaling, the scaler only keeps the fp16 path identical
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    steps_per_epoch = len(train_ld)
    if cfg.max_steps is not None:
        cfg.epochs = max(1, int(round(cfg.max_steps / steps_per_epoch)))
        log.info(f"max_steps={cfg.max_steps} with {steps_per_epoch} steps/epoch "
                 f"-> {cfg.epochs} epochs")
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    base_lrs = [g["lr"] for g in opt.param_groups]

    history, best = [], {"dice": -1.0, "epoch": -1, "which": None}
    gstep, start_epoch = 0, 0

    resume_path = out_dir / "resume.pt"
    if cfg.resume and resume_path.exists():
        try:
            ck = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            if ema and ck.get("ema"):
                ema.shadow.load_state_dict(ck["ema"])
            history, best = ck["history"], ck["best"]
            gstep, start_epoch = ck["gstep"], ck["epoch"] + 1
            # RNG states must be CPU tensors after loading with map_location=device
            torch.set_rng_state(ck["rng_cpu"].cpu().to(torch.uint8))
            if ck.get("rng_cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(
                    [s.cpu().to(torch.uint8) for s in ck["rng_cuda"]])
            np.random.set_state(ck["rng_np"])
            log.info(f"resumed from epoch {ck['epoch']} (best val dice so far "
                     f"{best['dice']:.5f}); {cfg.epochs - start_epoch} epochs remain")
        except Exception as e:
            log.warning(f"resume checkpoint unusable ({type(e).__name__}: {e}); starting fresh")
            history, best, gstep, start_epoch = [], {"dice": -1.0, "epoch": -1, "which": None}, 0, 0

    def save_resume(epoch: int):
        tmp = resume_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(),
                    "ema": ema.shadow.state_dict() if ema else None,
                    "opt": opt.state_dict(), "history": history, "best": best,
                    "gstep": gstep, "epoch": epoch,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "rng_np": np.random.get_state()}, tmp)
        tmp.replace(resume_path)  # atomic write

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        meters: dict[str, AverageMeter] = {}
        t0 = time.time()
        for batch in train_ld:
            lr_scale = cosine_warmup(gstep, total_steps, warmup_steps)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_scale

            img = batch["image"].to(device, non_blocking=True)
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            prov = batch.get("provenance")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
                out = model(img, provenance=prov)
                out = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
                loss, logs = compute_loss(out, batch, cfg, seg_loss, epoch)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            if ema:
                ema.update(model)

            for k, v in logs.items():
                meters.setdefault(k, AverageMeter()).update(v, img.size(0))
            gstep += 1

        rec = {"epoch": epoch, "lr": opt.param_groups[-1]["lr"],
               "time_s": round(time.time() - t0, 1),
               **{k: round(m.avg, 5) for k, m in meters.items()}}

        if (epoch + 1) % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            surf = (epoch == cfg.epochs - 1) or (epoch + 1) % 10 == 0
            r_raw = evaluate(model, val_ld, device, surface=surf)["aggregate"]
            rec.update({f"val_{k}": round(v, 5) for k, v in r_raw.items()})
            cands = [("raw", r_raw["dice"], model)]
            if ema:
                r_ema = evaluate(ema.shadow, val_ld, device, surface=surf)["aggregate"]
                rec.update({f"valema_{k}": round(v, 5) for k, v in r_ema.items()})
                cands.append(("ema", r_ema["dice"], ema.shadow))
            which, dice, net = max(cands, key=lambda t: t[1])
            if dice > best["dice"]:
                best = {"dice": dice, "epoch": epoch, "which": which}
                torch.save({"model": net.state_dict(), "cfg": asdict(cfg),
                            "epoch": epoch, "val_dice": dice, "which": which},
                           out_dir / "best.pt")
        history.append(rec)
        save_json(history, out_dir / "history.json")
        log.info(" ".join(f"{k}={v}" for k, v in rec.items()))
        if cfg.checkpoint_every and ((epoch + 1) % cfg.checkpoint_every == 0):
            save_resume(epoch)

    torch.save({"model": model.state_dict(), "ema": ema.shadow.state_dict() if ema else None,
                "cfg": asdict(cfg), "epoch": cfg.epochs - 1}, out_dir / "last.pt")
    resume_path.unlink(missing_ok=True)  # run finished, snapshot no longer needed
    summary = {"best": best, "final_epoch": history[-1], "params": count_parameters(model)}
    save_json(summary, out_dir / "summary.json")
    log.info(f"BEST val dice={best['dice']:.5f} @ epoch {best['epoch']} ({best['which']})")
    return summary
