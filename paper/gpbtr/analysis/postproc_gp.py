"""Comparison after standard mask post-processing -> postproc_gp.json.

Largest 8-connected component, holes filled and a 5 x 5 binary median filter, the same for every model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "btr_plan"))
import btr_eval as E  # noqa: E402
from src.utils.metrics import surface_metrics  # noqa: E402

EXP = ROOT / "experiments"
HERE = Path(__file__).resolve().parent
OUT = HERE / "postproc_gp.json"
RAW = HERE / "postproc_perimage.npz"
MAIN = "full"
BASELINES = ["emcad", "cto", "pointrend", "none", "segformer", "deeplabv3p", "unet"]
SEEDS = [1337, 2024, 31415]
CROSS = ndimage.generate_binary_structure(2, 1)
EIGHT = np.ones((3, 3), bool)
LOWER = {"hd95": True}


def boundary_len(m):
    return int((m & ~ndimage.binary_erosion(m, CROSS, border_value=0)).sum())


def postprocess(m):
    lab, n = ndimage.label(m, EIGHT)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    m = ndimage.binary_fill_holes(m)
    return ndimage.median_filter(m.astype(np.uint8), size=5).astype(bool)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def score(m, gt):
    s = surface_metrics(m, gt, nsd_tolerances=(2.0, 5.0))
    return 100 * s["nsd@2"], 100 * s["nsd@5"], s["hd95"], 100 * dice(m, gt)


def run_model(g, ds, gts, row):
    out = {k: [] for k in ("raw_nsd2", "raw_nsd5", "raw_hd95", "raw_dice", "pp_nsd2", "pp_nsd5", "pp_hd95",
                           "pp_dice", "cc", "len_ratio")}
    ids_ref = None
    for s in SEEDS:
        prob, ids = E.predict(EXP / f"pb100_{g}_s{s}", "last", "test", cache_name=("ph2" if ds == "ph2" else "isic2018"))
        order = np.argsort(ids)
        ids = [ids[i] for i in order]
        prob = prob[order]
        ids_ref = ids_ref or ids
        assert ids == ids_ref
        cols = {k: [] for k in out}
        for p, iid in zip(prob, ids):
            gt = np.asarray(gts[row[iid]]).astype(bool)
            m = p >= 0.5
            cols["cc"].append(ndimage.label(m, EIGHT)[1])
            cols["len_ratio"].append(boundary_len(m) / max(boundary_len(gt), 1))
            for tag, mm in (("raw", m), ("pp", postprocess(m))):
                n2, n5, hd, dc = score(mm, gt)
                cols[f"{tag}_nsd2"].append(n2)
                cols[f"{tag}_nsd5"].append(n5)
                cols[f"{tag}_hd95"].append(hd)
                cols[f"{tag}_dice"].append(dc)
        for k in out:
            out[k].append(cols[k])
        print(f"  {g:10s} {ds:4s} seed {s}: raw NSD@2 {np.mean(cols['raw_nsd2']):.2f}  pp {np.mean(cols['pp_nsd2']):.2f}  "
              f"cc {np.mean(cols['cc']):.2f}", flush=True)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def main():
    cache = ROOT / "data" / "cache" / "isic2018_512"
    isic_gt = np.load(cache / "test_masks.npy", mmap_mode="r")
    isic_row = {iid: i for i, iid in enumerate(pd.read_csv(cache / "test_meta.csv").image_id)}
    ph2_gt, _, ph2_row = E.ph2_cache()
    data = {}
    for ds, gts, row in (("isic", isic_gt, isic_row), ("ph2", ph2_gt, ph2_row)):
        for g in [MAIN] + BASELINES:
            data[(g, ds)] = run_model(g, ds, gts, row)
    np.savez_compressed(RAW, **{f"{g}|{ds}|{k}": v for (g, ds), d in data.items() for k, v in d.items()})

    res = {"variants": {"raw": "thresholded output", "pp": "largest component + holes filled + 5x5 median"},
           "means": {}, "full_minus": {}, "primary_pp": {}}
    for (g, ds), d in data.items():
        res["means"][f"{g}:{ds}"] = {k: {"mean": float(v.mean(axis=1).mean()), "sd": float(v.mean(axis=1).std(ddof=1)),
                                         "median_image": float(np.median(v))} for k, v in d.items()}
    fam = []
    for ds in ("isic", "ph2"):
        a = data[(MAIN, ds)]
        for b in BASELINES:
            bb = data[(b, ds)]
            r = {}
            for m in ("nsd2", "nsd5", "hd95", "dice"):
                for tag in ("raw", "pp"):
                    r[f"{tag}_{m}"] = E.two_level_bootstrap(a[f"{tag}_{m}"], bb[f"{tag}_{m}"], lower_better=LOWER.get(m, False))
            res["full_minus"][f"{ds}:{b}"] = r
            fam.append((f"{ds}:{b}", r["pp_nsd2"]))
    two = lambda t: min(1.0, 2 * min(t["p_boot_improve"], 1 - t["p_boot_improve"]))  # noqa: E731
    hb = E.holm([two(t) for _, t in fam])
    hw = E.holm([t["wilcoxon_p"] for _, t in fam])
    res["primary_pp"] = {k: {**t, "p_boot_holm": a, "wilcoxon_holm": w} for (k, t), a, w in zip(fam, hb, hw)}
    OUT.write_text(json.dumps(res, indent=1))
    for k, t in res["primary_pp"].items():
        print(f"[pp NSD@2] {k:16s} {t['diff']:+.2f} [{t['ci_low']:+.2f}, {t['ci_high']:+.2f}]  p_holm {t['p_boot_holm']:.4f}")
    for ds in ("isic", "ph2"):
        print(ds, {g: (round(res['means'][f'{g}:{ds}']['raw_nsd2']['mean'], 2), round(res['means'][f'{g}:{ds}']['pp_nsd2']['mean'], 2),
                       round(res['means'][f'{g}:{ds}']['pp_dice']['mean'], 2), round(res['means'][f'{g}:{ds}']['cc']['mean'], 2))
                   for g in [MAIN] + BASELINES})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
