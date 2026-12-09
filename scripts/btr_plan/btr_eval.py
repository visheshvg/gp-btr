"""Inference, re-scoring, PH2 caching and bootstrap helpers used by the evaluation scripts."""
from __future__ import annotations

import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.dataset import DataConfig, ISIC2018  # noqa: E402
from src.engine.evaluate import load_native_gt, load_run, predict_probs  # noqa: E402
from src.utils.metrics import confusion_counts, overlap_metrics, surface_metrics  # noqa: E402

cv2.setNumThreads(0)

EXP = ROOT / "experiments"
PLAN = EXP / "_btr_plan"
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
FIXED_THRESHOLD = 0.5
NSD_TOLERANCES = (1.0, 2.0, 3.0, 5.0, 10.0)
GT_VARIANTS = ("area", "nearest")
SURFACE_KEYS = ["hd95", "assd"] + [f"nsd@{t:g}" for t in NSD_TOLERANCES]


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def isic_cache(split: str):
    root = ROOT / "data" / "cache" / "isic2018_512"
    masks = np.load(root / f"{split}_masks.npy", mmap_mode="r")
    meta = pd.read_csv(root / f"{split}_meta.csv")
    return masks, {v: i for i, v in enumerate(meta.image_id)}, meta


def isic_nearest_gt(split: str, log=print) -> np.ndarray:
    """Nearest-neighbour 512x512 masks built from the original annotation PNGs."""
    path = PLAN / "gt" / f"isic2018_{split}_nearest512.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    area, _, meta = isic_cache(split)
    arr = np.zeros((len(meta), 512, 512), np.uint8)
    t0 = time.time()
    for i, iid in enumerate(meta.image_id):
        g = load_native_gt(split, iid).astype(np.uint8)
        arr[i] = cv2.resize(g, (512, 512), interpolation=cv2.INTER_NEAREST)
    _atomic_save_npy(path, arr)
    diff = float(np.mean(arr != np.asarray(area)))
    log(f"built nearest-neighbour GT for ISIC {split}: {len(meta)} masks in {time.time() - t0:.0f}s; "
        f"{100 * diff:.3f}% of pixels differ from the area-resampled GT")
    return np.load(path, mmap_mode="r")


class NativeGT:
    """Native-resolution ground truth, kept bit-packed in memory once loaded."""

    def __init__(self, loader):
        self.loader = loader
        self.cache: dict[str, tuple] = {}

    def __call__(self, iid: str) -> np.ndarray:
        if iid not in self.cache:
            g = self.loader(iid).astype(bool)
            self.cache[iid] = (np.packbits(g, axis=None), g.shape)
        packed, shape = self.cache[iid]
        return np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)


_NATIVE: dict[str, NativeGT] = {}


def native_gt(dataset: str) -> NativeGT:
    if dataset not in _NATIVE:
        if dataset.startswith("isic2018_"):
            split = dataset.split("_", 1)[1]
            _NATIVE[dataset] = NativeGT(lambda iid, s=split: load_native_gt(s, iid))
        elif dataset == "ph2":
            meta = pd.read_csv(ROOT / "data" / "cache" / "ph2_512" / "test_meta.csv")
            paths = dict(zip(meta.image_id, meta.mask_path))
            _NATIVE[dataset] = NativeGT(
                lambda iid: cv2.imread(str(ROOT / paths[iid]), cv2.IMREAD_GRAYSCALE) > 127)
        else:
            raise KeyError(dataset)
    return _NATIVE[dataset]


def prepare_ph2(zip_path: Path, log=print) -> Path:
    """Cache PH2 from the original distribution at native resolution and at 512 x 512."""
    out = ROOT / "data" / "cache" / "ph2_512"
    if (out / "provenance.json").exists():
        return out
    raw = ROOT / "data" / "ph2_raw"
    if not (raw / "PH2Dataset").exists():
        log(f"extracting {zip_path} -> {raw}")
        raw.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            members = [m for m in z.namelist()
                       if ("_Dermoscopic_Image/" in m and m.lower().endswith(".bmp"))
                       or m.lower().endswith("_lesion.bmp")
                       or m.endswith(("Readme.txt", "PH2_dataset.txt"))]
            z.extractall(raw, members)
    base = raw / "PH2Dataset" / "PH2 Dataset images"
    cases = sorted(p.name for p in base.iterdir() if p.is_dir())
    n = len(cases)
    if n != 200:
        raise RuntimeError(f"expected 200 PH2 cases, found {n}")
    imgs = np.zeros((n, 512, 512, 3), np.uint8)
    area = np.zeros((n, 512, 512), np.uint8)
    near = np.zeros((n, 512, 512), np.uint8)
    rows = []
    for i, c in enumerate(cases):
        im = cv2.imread(str(base / c / f"{c}_Dermoscopic_Image" / f"{c}.bmp"), cv2.IMREAD_COLOR)
        mk_path = base / c / f"{c}_lesion" / f"{c}_lesion.bmp"
        mk = cv2.imread(str(mk_path), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            raise RuntimeError(f"could not read PH2 case {c}")
        if im.shape[:2] != mk.shape[:2]:
            raise RuntimeError(f"image/mask size mismatch for {c}: {im.shape} vs {mk.shape}")
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        m = (mk > 127).astype(np.uint8)
        imgs[i] = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
        area[i] = (cv2.resize(m.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) >= 0.5)
        near[i] = cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST)
        rows.append({"image_id": c, "orig_h": im.shape[0], "orig_w": im.shape[1],
                     "lesion_frac": float(m.mean()),
                     "mask_path": str(mk_path.relative_to(ROOT)).replace("\\", "/")})
    out.mkdir(parents=True, exist_ok=True)
    _atomic_save_npy(out / "test_images.npy", imgs)
    _atomic_save_npy(out / "test_masks.npy", area)
    _atomic_save_npy(out / "test_masks_nearest.npy", near)
    pd.DataFrame(rows).to_csv(out / "test_meta.csv", index=False)
    _atomic_write_json(out / "provenance.json", {
        "source": str(zip_path), "source_bytes": zip_path.stat().st_size, "n": n,
        "note": "original PH2 distribution (native resolution); area-resized to 512x512 "
                "like ISIC 2018; masks thresholded at 0.5 after area resampling",
        "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    log(f"cached {n} PH2 cases -> {out} (native sizes {min(r['orig_h'] for r in rows)}-"
        f"{max(r['orig_h'] for r in rows)} x {min(r['orig_w'] for r in rows)}-{max(r['orig_w'] for r in rows)})")
    return out


def ph2_cache():
    root = ROOT / "data" / "cache" / "ph2_512"
    meta = pd.read_csv(root / "test_meta.csv")
    return (np.load(root / "test_masks.npy", mmap_mode="r"),
            np.load(root / "test_masks_nearest.npy", mmap_mode="r"),
            {v: i for i, v in enumerate(meta.image_id)})


def predict(run_dir: Path, which: str, split: str, cache_name: str = "isic2018", bs: int = 8):
    model, cfg, _ = load_run(run_dir, which)
    data = DataConfig(**{**cfg["data"], "return_sdt": False, "cache_name": cache_name,
                         "cache_size": 512, "img_size": cfg["data"].get("img_size", 512)})
    ld = DataLoader(ISIC2018(split, data, train=False), batch_size=bs, num_workers=0)
    prob, ids = predict_probs(model, ld)
    del model
    torch.cuda.empty_cache()
    return prob.astype(np.float16), list(ids)


def select_threshold(prob: np.ndarray, ids, gt_area, row) -> tuple[float, list]:
    """Threshold with the best validation Dice at 512 x 512, ties broken towards 0.5."""
    gts = np.stack([np.asarray(gt_area[row[i]]).astype(bool) for i in ids])
    gsum = gts.sum(axis=(1, 2))
    curve = []
    for t in THRESHOLD_GRID:
        pred = prob >= t
        inter = (pred & gts).sum(axis=(1, 2))
        dice = 2 * inter / np.maximum(pred.sum(axis=(1, 2)) + gsum, 1)
        dice = np.where((pred.sum(axis=(1, 2)) + gsum) == 0, 1.0, dice)
        curve.append({"threshold": float(t), "val_dice": float(dice.mean())})
    best = max(c["val_dice"] for c in curve)
    cands = [c["threshold"] for c in curve if c["val_dice"] >= best - 1e-12]
    return float(min(cands, key=lambda t: (abs(t - 0.5), t))), curve


def score(prob: np.ndarray, ids, gt_area, gt_near, row, thresholds: dict,
          native: NativeGT | None = None) -> pd.DataFrame:
    rows = []
    for i, iid in enumerate(ids):
        p = prob[i].astype(np.float32)
        ga = np.asarray(gt_area[row[iid]]).astype(bool)
        gn = np.asarray(gt_near[row[iid]]).astype(bool)
        r = {"image_id": iid}
        if native is not None:
            gnat = native(iid)
            p_up = cv2.resize(p, (gnat.shape[1], gnat.shape[0]), interpolation=cv2.INTER_LINEAR)
        for tname, t in thresholds.items():
            pred = p >= t
            for gname, g in (("area", ga), ("nearest", gn)):
                o = overlap_metrics(confusion_counts(pred, g))
                s = surface_metrics(pred, g, nsd_tolerances=NSD_TOLERANCES)
                r[f"{tname}|{gname}|dice512"] = o["dice"]
                r[f"{tname}|{gname}|iou512"] = o["iou"]
                for k in SURFACE_KEYS:
                    r[f"{tname}|{gname}|{k}"] = s[k]
                r[f"{tname}|{gname}|surface_undefined"] = s["surface_undefined"]
            if native is not None:
                o = overlap_metrics(confusion_counts(p_up >= t, gnat))
                r[f"{tname}|native|dice"] = o["dice"]
                r[f"{tname}|native|iou"] = o["iou"]
        rows.append(r)
    return pd.DataFrame(rows)


def rescore(run: str, split: str, which: str = "last_ema", log=print) -> dict:
    """Re-score one checkpoint on 'val', 'test' (ISIC 2018) or 'ph2'."""
    out_dir = PLAN / "rescore" / run
    jpath = out_dir / f"{which}_{split}.json"
    if jpath.exists():
        return json.loads(jpath.read_text(encoding="utf-8"))
    run_dir = EXP / run
    t0 = time.time()
    if split == "val":
        area, row, _ = isic_cache("val")
        near = isic_nearest_gt("val", log)
        prob, ids = predict(run_dir, which, "val")
        t_star, curve = select_threshold(prob, ids, area, row)
        df = score(prob, ids, area, near, row, {"tuned": t_star, "fixed": FIXED_THRESHOLD})
        res = {"run": run, "which": which, "split": "val", "threshold": t_star, "curve": curve}
        # consistency check against the metrics the trainer logged for the same weights
        summ = json.loads((run_dir / "summary.json").read_text())
        fe = summ.get("final_epoch", {})
        if which == "last_ema" and "valema_dice" in fe:
            res["check_vs_trainer"] = {
                "dice": float(df["fixed|area|dice512"].mean() - fe["valema_dice"]),
                "nsd@2": float(df["fixed|area|nsd@2"].mean() - fe.get("valema_nsd@2", np.nan))}
    else:
        val = rescore(run, "val", which, log)
        t_star = val["threshold"]
        if split == "test":
            area, row, _ = isic_cache("test")
            near = isic_nearest_gt("test", log)
            prob, ids = predict(run_dir, which, "test")
            nat = native_gt("isic2018_test")
        elif split == "ph2":
            area, near, row = ph2_cache()
            prob, ids = predict(run_dir, which, "test", cache_name="ph2")
            nat = native_gt("ph2")
        else:
            raise KeyError(split)
        df = score(prob, ids, area, near, row, {"tuned": t_star, "fixed": FIXED_THRESHOLD}, nat)
        res = {"run": run, "which": which, "split": split, "threshold": t_star}
    res["n"] = int(len(df))
    res["agg"] = {c: float(df[c].mean()) for c in df.columns if c != "image_id"}
    res["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{which}_{split}_perimage.csv.gz", index=False, compression="gzip")
    _atomic_write_json(jpath, res)
    return res


def per_image(run: str, split: str, which: str = "last_ema") -> pd.DataFrame:
    return pd.read_csv(PLAN / "rescore" / run / f"{which}_{split}_perimage.csv.gz").set_index("image_id")


def group_stats(results: list[dict], key: str) -> dict:
    v = [r["agg"][key] for r in results if key in r["agg"]]
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "per_seed": [float(x) for x in v], "n_seeds": len(v)}


def two_level_bootstrap(A: np.ndarray, B: np.ndarray, n_boot: int = 10000, seed: int = 0,
                        lower_better: bool = False) -> dict:
    """Paired difference of means, resampling the images and the training seeds of each model.

    A and B have shape (seeds, images), positive means A is better.
    """
    rng = np.random.default_rng(seed)
    sa, n = A.shape
    sb = B.shape[0]
    sign = -1.0 if lower_better else 1.0
    point = sign * (A.mean() - B.mean())
    boot = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n) / n
        ma = (A[rng.integers(0, sa, sa)] @ w).mean()
        mb = (B[rng.integers(0, sb, sb)] @ w).mean()
        boot[b] = sign * (ma - mb)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ia, ib = A.mean(0), B.mean(0)
    d = sign * (ia - ib)
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(ia, ib).pvalue)
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "p_boot_improve": float((boot > 0).mean()), "wilcoxon_p": p,
            "frac_images_better": float((d > 0).mean()), "n_images": int(n),
            "seeds_a": int(sa), "seeds_b": int(sb)}


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m, run, adj = len(ps), 0.0, [0.0] * len(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def complexity(model_name: str, overrides: dict) -> dict:
    from torch.utils.flop_counter import FlopCounterMode

    from src.models.registry import build_model
    m = build_model(model_name, pretrained=False, **overrides).cuda().eval()
    x = torch.randn(1, 3, 512, 512, device="cuda")
    params = sum(p.numel() for p in m.parameters()) / 1e6
    try:
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(x)
        gflops = fc.get_total_flops() / 1e9
    except Exception:  # noqa: BLE001
        gflops = float("nan")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            m(x)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 100 * 1000
    del m
    torch.cuda.empty_cache()
    return {"params_M": round(params, 2), "gflops": round(gflops, 1), "latency_ms": round(ms, 1)}


def cleanup_raw_ph2() -> None:
    """Remove the extracted PH2 BMPs once the cache exists. Native-resolution Dice reads them."""
    shutil.rmtree(ROOT / "data" / "ph2_raw", ignore_errors=True)
