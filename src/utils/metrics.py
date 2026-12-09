"""Segmentation metrics and paired tests.

Surface metrics here count inner-boundary pixels (4-connectivity). The paper reports the
length-weighted DeepMind implementation instead (paper/gpbtr/analysis/robust_gp.py).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon


def confusion_counts(pred: np.ndarray, gt: np.ndarray) -> dict[str, int]:
    pred = pred.astype(bool).ravel()
    gt = gt.astype(bool).ravel()
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size - tp - fp - fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def overlap_metrics(c: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    both_empty = (tp + fp + fn) == 0
    dice = 1.0 if both_empty else 2 * tp / (2 * tp + fp + fn)
    iou = 1.0 if both_empty else tp / (tp + fp + fn)
    precision = 1.0 if (tp + fp) == 0 else tp / (tp + fp)
    recall = 1.0 if (tp + fn) == 0 else tp / (tp + fn)
    specificity = 1.0 if (tn + fp) == 0 else tn / (tn + fp)
    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
    }


_CONN4 = ndimage.generate_binary_structure(2, 1)


def boundary_points(mask: np.ndarray) -> np.ndarray:
    """(K, 2) coordinates of the inner boundary of a binary mask."""
    mask = mask.astype(bool)
    if not mask.any():
        return np.empty((0, 2), dtype=np.float64)
    eroded = ndimage.binary_erosion(mask, structure=_CONN4, border_value=0)
    return np.argwhere(mask & ~eroded).astype(np.float64)


def surface_metrics(
    pred: np.ndarray, gt: np.ndarray, nsd_tolerances: tuple[float, ...] = (2.0, 5.0)
) -> dict[str, float]:
    h, w = gt.shape[:2]
    diag = float(np.hypot(h, w))
    a = boundary_points(pred)
    b = boundary_points(gt)

    if len(a) == 0 and len(b) == 0:
        out = {"hd95": 0.0, "hd": 0.0, "assd": 0.0, "surface_undefined": 0.0}
        out.update({f"nsd@{t:g}": 1.0 for t in nsd_tolerances})
        return out
    if len(a) == 0 or len(b) == 0:
        out = {"hd95": diag, "hd": diag, "assd": diag, "surface_undefined": 1.0}
        out.update({f"nsd@{t:g}": 0.0 for t in nsd_tolerances})
        return out

    d_ab, _ = cKDTree(b).query(a, k=1)  # pred surface -> gt surface
    d_ba, _ = cKDTree(a).query(b, k=1)  # gt surface -> pred surface

    out = {
        "hd95": float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95))),
        "hd": float(max(d_ab.max(), d_ba.max())),
        "assd": float((d_ab.sum() + d_ba.sum()) / (len(d_ab) + len(d_ba))),
        "surface_undefined": 0.0,
    }
    for t in nsd_tolerances:
        # Normalised Surface Dice: fraction of surface points on both sides that lie
        # within tolerance t of the other surface.
        out[f"nsd@{t:g}"] = float(
            (np.count_nonzero(d_ab <= t) + np.count_nonzero(d_ba <= t)) / (len(d_ab) + len(d_ba))
        )
    return out


def compute_all(pred: np.ndarray, gt: np.ndarray, surface: bool = True) -> dict[str, float]:
    m = overlap_metrics(confusion_counts(pred, gt))
    if surface:
        m.update(surface_metrics(pred, gt))
    return m


def error_distance_profile(pred: np.ndarray, gt: np.ndarray, max_dist: int = 40) -> np.ndarray:
    """Histogram of misclassified pixels binned by distance to the GT boundary."""
    gt = gt.astype(bool)
    inside = ndimage.distance_transform_edt(gt)
    outside = ndimage.distance_transform_edt(~gt)
    # unsigned distance to the boundary, boundary pixels sit at about 0
    dist = np.where(gt, inside - 1, outside)
    dist = np.clip(dist, 0, max_dist)
    err = pred.astype(bool) != gt

    bins = np.minimum(dist.astype(np.int32), max_dist)
    total = np.bincount(bins.ravel(), minlength=max_dist + 1)
    errors = np.bincount(bins.ravel(), weights=err.ravel().astype(np.float64), minlength=max_dist + 1)
    return np.stack([errors, total], axis=1)


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> dict[str, float]:
    """Bootstrap CI for mean(a) - mean(b) over paired per-image scores."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, "paired test needs matching per-image scores"
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(len(diff)),
    }


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    """Wilcoxon signed-rank + paired bootstrap on per-image scores."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    res = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    diff = a - b
    if np.allclose(diff, 0):
        res["wilcoxon_p"] = 1.0
        res["wilcoxon_stat"] = 0.0
    else:
        stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        res["wilcoxon_p"] = float(p)
        res["wilcoxon_stat"] = float(stat)
    # Non-parametric effect size (rank-biserial via the sign of paired differences).
    nz = diff[diff != 0]
    res["effect_size_rb"] = float(np.sign(nz).mean()) if len(nz) else 0.0
    return res


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down correction over a family of comparisons."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[k] = {"p_raw": float(p), "p_holm": float(adj), "significant": bool(adj < alpha)}
    return out
