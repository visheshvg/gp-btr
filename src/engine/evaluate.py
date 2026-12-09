"""Test-set evaluation at native resolution and at 512 x 512."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import DataConfig, ISIC2018
from src.models.registry import build_model
from src.utils.common import PROJECT_ROOT, save_json
from src.utils.metrics import compute_all, confusion_counts, overlap_metrics

cv2.setNumThreads(0)

GT_DIRS = {
    "train": "ISIC2018_Task1_Training_GroundTruth",
    "val": "ISIC2018_Task1_Validation_GroundTruth",
    "test": "ISIC2018_Task1_Test_GroundTruth",
}


def load_native_gt(split: str, image_id: str) -> np.ndarray:
    p = PROJECT_ROOT / "data" / "isic2018" / GT_DIRS[split] / f"{image_id}_segmentation.png"
    gt = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(p)
    return gt > 127


@torch.no_grad()
def predict_probs(model, loader, device="cuda", tta: bool = False) -> tuple[np.ndarray, list[str]]:
    """Returns (N, H, W) float32 probabilities at the working resolution."""
    model.eval()
    probs, ids = [], []
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(img)["logits"].float()
            p = torch.sigmoid(logit)
            if tta:
                # 4x dihedral TTA (identity, h-flip, v-flip, hv-flip)
                acc = p
                for dims in ([3], [2], [2, 3]):
                    q = torch.sigmoid(model(torch.flip(img, dims))["logits"].float())
                    acc = acc + torch.flip(q, dims)
                p = acc / 4.0
        probs.append(p[:, 0].float().cpu().numpy())
        ids.extend(batch["image_id"])
    return np.concatenate(probs, 0), ids


def score_split(prob: np.ndarray, ids: list[str], split: str, threshold: float,
                native: bool = True, res512: bool = True) -> dict:
    cache_root = PROJECT_ROOT / "data" / "cache" / f"isic2018_{prob.shape[-1]}"
    masks512 = np.load(cache_root / f"{split}_masks.npy", mmap_mode="r")
    meta = pd.read_csv(cache_root / f"{split}_meta.csv")
    id_to_row = {v: i for i, v in enumerate(meta.image_id)}

    rows512, rows_native = [], []
    for i, iid in enumerate(ids):
        pred512 = prob[i] >= threshold
        if res512:
            gt512 = np.array(masks512[id_to_row[iid]]).astype(bool)
            m = compute_all(pred512, gt512, surface=True)
            m["image_id"] = iid
            rows512.append(m)
        if native:
            gt = load_native_gt(split, iid)
            h, w = gt.shape
            p_up = cv2.resize(prob[i], (w, h), interpolation=cv2.INTER_LINEAR)
            m = overlap_metrics(confusion_counts(p_up >= threshold, gt))
            m["image_id"] = iid
            rows_native.append(m)

    def agg(rows):
        if not rows:
            return None
        keys = [k for k in rows[0] if k != "image_id"]
        return {k: float(np.mean([r[k] for r in rows])) for k in keys} | {"n": len(rows)}

    return {
        "res512": {"aggregate": agg(rows512), "per_image": rows512},
        "native": {"aggregate": agg(rows_native), "per_image": rows_native},
    }


def select_threshold(model, val_loader, device="cuda", tta: bool = False,
                     grid=np.arange(0.30, 0.71, 0.05)) -> tuple[float, list]:
    """Pick the binarisation threshold on the validation split only."""
    prob, ids = predict_probs(model, val_loader, device, tta)
    cache_root = PROJECT_ROOT / "data" / "cache" / f"isic2018_{prob.shape[-1]}"
    masks = np.load(cache_root / "val_masks.npy", mmap_mode="r")
    meta = pd.read_csv(cache_root / "val_meta.csv")
    id_to_row = {v: i for i, v in enumerate(meta.image_id)}
    gts = np.stack([np.array(masks[id_to_row[i]]).astype(bool) for i in ids])
    curve = []
    for t in grid:
        d = [overlap_metrics(confusion_counts(prob[i] >= t, gts[i]))["dice"] for i in range(len(ids))]
        curve.append({"threshold": float(t), "val_dice": float(np.mean(d))})
    best = max(curve, key=lambda c: c["val_dice"])
    return best["threshold"], curve


class ExternalSet(torch.utils.data.Dataset):
    """A cached external dataset (images.npy/masks.npy at its own native resolution)."""

    def __init__(self, cache_dir: Path, img_size: int):
        self.images = np.load(cache_dir / "test_images.npy", mmap_mode="r")
        self.masks = np.load(cache_dir / "test_masks.npy", mmap_mode="r")
        self.meta = pd.read_csv(cache_dir / "test_meta.csv")
        self.img_size = img_size
        from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD

        self.mean = np.array(IMAGENET_MEAN, np.float32)
        self.std = np.array(IMAGENET_STD, np.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = np.array(self.images[i])
        if img.shape[0] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return {"image": torch.from_numpy(x).permute(2, 0, 1),
                "image_id": self.meta.image_id.iloc[i]}


def evaluate_external(run_dir: Path, cache_name: str = "ph2_256", threshold: float = 0.5,
                      tta: bool = False, batch_size: int = 8, num_workers: int = 4,
                      device: str = "cuda") -> dict:
    """Zero-shot evaluation on an external dataset without any tuning."""
    model, cfg, ckpt = load_run(run_dir, "best", device)
    cache = PROJECT_ROOT / "data" / "cache" / cache_name
    ds = ExternalSet(cache, cfg["data"]["img_size"])
    ld = DataLoader(ds, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    prob, ids = predict_probs(model, ld, device, tta)

    native_h = ds.masks.shape[1]
    rows = []
    for i, iid in enumerate(ids):
        p = prob[i]
        if p.shape[0] != native_h:
            p = cv2.resize(p, (ds.masks.shape[2], native_h), interpolation=cv2.INTER_LINEAR)
        gt = np.array(ds.masks[i]).astype(bool)
        m = compute_all(p >= threshold, gt, surface=True)
        m["image_id"] = iid
        rows.append(m)
    keys = [k for k in rows[0] if k != "image_id"]
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys} | {"n": len(rows)}

    out = {"run": run_dir.name, "model": cfg["model"], "seed": cfg["seed"],
           "external": cache_name, "threshold": threshold, "tta": tta, "aggregate": agg}
    save_json(out, run_dir / f"eval_{cache_name}.json")
    pd.DataFrame(rows).to_csv(run_dir / f"perimage_{cache_name}_t0.5_native.csv", index=False)
    return out


def load_run(run_dir: Path, which: str = "best", device="cuda",
             disable_refinement: bool = False):
    """`disable_refinement` scores BANDSeg weights with the band refinement switched off at inference only."""
    # 'last_ema' scores the EMA weights of the final epoch
    file = "last" if which == "last_ema" else which
    ckpt = torch.load(run_dir / f"{file}.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    overrides = dict(cfg.get("model_overrides", {}))
    state = ckpt["model"] if "model" in ckpt else ckpt
    if which == "last_ema":
        if ckpt.get("ema") is None:
            raise ValueError(f"{run_dir.name} has no EMA weights in last.pt")
        state = ckpt["ema"]
    # older runs have no decoder_type override, so infer it from the weights
    if cfg["model"].startswith("bandseg") and "decoder_type" not in overrides:
        overrides["decoder_type"] = "fpn" if any(
            k.startswith("decoder.lateral") for k in state) else "unet"
    model = build_model(cfg["model"], pretrained=False,
                        img_size=cfg["data"]["img_size"], **overrides)
    model.load_state_dict(state)
    if disable_refinement and hasattr(model, "cfg"):
        model.cfg.use_btr = False
    return model.to(device), cfg, ckpt


def evaluate_run(run_dir: Path, split: str = "test", tta: bool = False,
                 tune_threshold: bool = True, batch_size: int = 8,
                 num_workers: int = 6, device: str = "cuda", which: str = "best") -> dict:
    """`which="last"` re-scores the final epoch instead of the val-selected checkpoint."""
    model, cfg, ckpt = load_run(run_dir, which, device)
    data = DataConfig(**{**cfg["data"], "return_sdt": False})

    threshold, curve = 0.5, None
    if tune_threshold:
        val_ld = DataLoader(ISIC2018("val", data, train=False), batch_size=batch_size,
                            num_workers=num_workers, pin_memory=True)
        threshold, curve = select_threshold(model, val_ld, device, tta)

    ld = DataLoader(ISIC2018(split, data, train=False), batch_size=batch_size,
                    num_workers=num_workers, pin_memory=True)
    prob, ids = predict_probs(model, ld, device, tta)

    res = {}
    for tname, thr in {"t0.5": 0.5, "tval": threshold}.items():
        if tname == "tval" and abs(thr - 0.5) < 1e-9:
            continue
        res[tname] = score_split(prob, ids, split, thr)

    out = {
        "run": run_dir.name,
        "model": cfg["model"],
        "seed": cfg["seed"],
        "split": split,
        "tta": tta,
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_which": ckpt.get("which"),
        "val_dice_at_selection": ckpt.get("val_dice"),
        "which": which,
        "threshold_tuned": threshold,
        "threshold_curve": curve,
        # aggregates only, per-image scores go to a CSV for the paired tests
        "results": {t: {p: r[p]["aggregate"] for p in ("res512", "native")} for t, r in res.items()},
    }
    tag = f"{split}{'_tta' if tta else ''}{'' if which == 'best' else '_' + which}"
    save_json(out, run_dir / f"eval_{tag}.json")
    # per-image scores for the paired tests
    for tname, r in res.items():
        for proto in ("res512", "native"):
            if r[proto]["per_image"]:
                pd.DataFrame(r[proto]["per_image"]).to_csv(
                    run_dir / f"perimage_{tag}_{tname}_{proto}.csv", index=False)
    return out
