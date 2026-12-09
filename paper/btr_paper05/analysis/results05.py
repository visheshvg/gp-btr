"""Collect the per-image results at threshold 0.5 -> results05.json.

ISIC 2018 test from the per-image CSVs of each run, PH2 from ph2_05.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "btr_plan"))
import btr_eval as E  # noqa: E402

EXP = ROOT / "experiments"
PH2 = EXP / "_paper05" / "ph2"
OUT = Path(__file__).resolve().parent / "results05.json"
SEEDS = [1337, 2024, 31415]
OURS = "btr_only"
GROUPS = ["btr_only", "pointrend", "no_pfm", "full", "no_sdt", "no_btr", "none", "segformer",
          "deeplabv3p", "unet"]
PROTOS = {"best": ("eval_test", ""), "last": ("eval_test_last", "last_")}
METRICS = {"dice": ("native", "dice", 100.0, False), "iou": ("native", "iou", 100.0, False),
           "hd95": ("res512", "hd95", 1.0, True), "nsd2": ("res512", "nsd@2", 100.0, False),
           "nsd5": ("res512", "nsd@5", 100.0, False)}
TEST_METRICS = ["dice", "nsd2", "nsd5", "hd95"]


def ms(v):
    v = [float(x) for x in v]
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "per_seed": v}


def runs(prefix: str, g: str) -> list[Path]:
    return [EXP / f"{prefix}_{g}_s{s}" for s in SEEDS]


def have(prefix: str, g: str, proto: str = "best") -> bool:
    return all((r / f"{PROTOS[proto][0]}.json").exists() for r in runs(prefix, g))


def isic_group(prefix: str, g: str) -> dict:
    rs = runs(prefix, g)
    sm = [json.loads((r / "summary.json").read_text()) for r in rs]
    out = {"params_M": sm[0]["params"]["total_params_M"],
           "val_final_nsd2": ms([100 * s["final_epoch"]["val_nsd@2"] for s in sm]),
           "val_final_dice": ms([100 * s["final_epoch"]["val_dice"] for s in sm]),
           "best_epoch": [s["best"]["epoch"] + 1 for s in sm]}
    for proto, (tag, _) in PROTOS.items():
        if not all((r / f"{tag}.json").exists() for r in rs):
            continue
        res = [json.loads((r / f"{tag}.json").read_text())["results"]["t0.5"] for r in rs]
        out[f"test_{proto}"] = {k: ms([sc * x[lvl][key] for x in res]) for k, (lvl, key, sc, _) in METRICS.items()}
    return out


def isic_per_image(g: str, proto: str) -> dict[str, np.ndarray]:
    """(seeds, images) arrays per metric, images in a fixed order."""
    pre = PROTOS[proto][1]
    frames = []
    for r in runs("pb100", g):
        r5 = pd.read_csv(r / f"perimage_test_{pre}t0.5_res512.csv").set_index("image_id")
        nt = pd.read_csv(r / f"perimage_test_{pre}t0.5_native.csv").set_index("image_id")
        frames.append((r5, nt))
    ids = sorted(frames[0][0].index)
    out = {}
    for k, (lvl, key, sc, _) in METRICS.items():
        out[k] = np.stack([sc * (nt if lvl == "native" else r5).loc[ids, key].to_numpy() for r5, nt in frames])
    return out


def ph2_per_image(g: str, proto: str) -> dict[str, np.ndarray] | None:
    files = [PH2 / f"pb100_{g}_s{s}_{proto}.csv" for s in SEEDS]
    if not all(f.exists() for f in files):
        return None
    dfs = [pd.read_csv(f).set_index("image_id") for f in files]
    ids = sorted(dfs[0].index)
    cols = {"dice": ("t05|native|dice", 100.0), "iou": ("t05|native|iou", 100.0),
            "hd95": ("t05|area|hd95", 1.0), "nsd2": ("t05|area|nsd@2", 100.0), "nsd5": ("t05|area|nsd@5", 100.0)}
    return {k: np.stack([sc * d.loc[ids, c].to_numpy() for d in dfs]) for k, (c, sc) in cols.items()}


HAM = EXP / "_paper05" / "ham"
HAM_META = ROOT / "data" / "cache" / "ham10000_512" / "test_meta.csv"


def ham_per_image(g: str, proto: str) -> dict[str, np.ndarray] | None:
    files = [HAM / f"pb100_{g}_s{s}_{proto}.csv" for s in SEEDS]
    if not all(f.exists() for f in files):
        return None
    dfs = [pd.read_csv(f).set_index("image_id") for f in files]
    ids = sorted(dfs[0].index)
    cols = {"dice": ("dice", 100.0), "iou": ("iou", 100.0), "hd95": ("hd95", 1.0),
            "nsd2": ("nsd@2", 100.0), "nsd5": ("nsd@5", 100.0)}
    out = {k: np.stack([sc * d.loc[ids, c].to_numpy() for d in dfs]) for k, (c, sc) in cols.items()}
    out["_ids"] = ids
    return out


def by_lesion(p: dict, lesion_of: dict) -> dict[str, np.ndarray]:
    """Average the images of each lesion, so photos of the same lesion are not counted as independent."""
    les = pd.Series([lesion_of[i] for i in p["_ids"]])
    codes, uniq = pd.factorize(les)
    counts = np.bincount(codes)
    out = {}
    for k, v in p.items():
        if k == "_ids":
            continue
        out[k] = np.stack([np.bincount(codes, weights=row) / counts for row in v])
    return out


def compare(pa: dict, pb: dict, metrics=TEST_METRICS) -> dict:
    return {m: E.two_level_bootstrap(pa[m], pb[m], lower_better=METRICS[m][3]) for m in metrics}


def add_holm(block: dict) -> None:
    """Holm over the comparisons of one table, separately per metric."""
    names = list(block)
    for m in TEST_METRICS:
        ps = [block[n][m]["wilcoxon_p"] for n in names if m in block[n]]
        for n, p in zip([n for n in names if m in block[n]], E.holm(ps)):
            block[n][m]["wilcoxon_p_holm"] = p


def main():
    res = {"threshold": 0.5, "ours": OURS, "isic": {}, "abl60": {}, "pb60": {}, "tests": {},
           "contrasts": {}, "ph2": {"groups": {}, "tests": {}}}
    groups = [g for g in GROUPS if have("pb100", g)]
    res["groups_available"] = groups
    for g in groups:
        res["isic"][g] = isic_group("pb100", g)
    for g in ["full", "no_pfm", "btr_only", "no_sdt", "no_btr"]:
        if have("abl60", g):
            res["abl60"][g] = isic_group("abl60", g)
    for g in ["none", "segformer"]:
        if have("pb60", g):
            res["pb60"][g] = isic_group("pb60", g)

    baselines = [g for g in ["pointrend", "none", "segformer", "deeplabv3p", "unet"] if g in groups]
    contrasts = {"btr_vs_backbone": ("btr_only", "none"), "sdt_btr_vs_backbone": ("no_pfm", "none"),
                 "btr_pfm_vs_backbone": ("no_sdt", "none"), "full_vs_no_btr": ("full", "no_btr"),
                 "sdt_band_vs_uncertainty_band": ("no_pfm", "btr_only"), "adding_pfm": ("full", "no_pfm"),
                 "pointrend_vs_backbone": ("pointrend", "none"), "btr_vs_pointrend": ("btr_only", "pointrend")}
    for proto in PROTOS:
        if not all(have("pb100", g, proto) for g in groups):
            continue
        pim = {g: isic_per_image(g, proto) for g in groups}
        block = {b: compare(pim[OURS], pim[b]) for b in baselines}
        add_holm(block)
        res["tests"][proto] = block
        res["contrasts"][proto] = {n: compare(pim[a], pim[b], ["dice", "nsd2"])
                                   for n, (a, b) in contrasts.items() if a in groups and b in groups}

    for proto in PROTOS:
        pim = {g: ph2_per_image(g, proto) for g in GROUPS}
        pim = {g: v for g, v in pim.items() if v is not None}
        res["ph2"]["groups"][proto] = {g: {m: ms(v[m].mean(axis=1)) for m in METRICS} for g, v in pim.items()}
        if OURS in pim:
            block = {b: compare(pim[OURS], pim[b]) for b in baselines if b in pim}
            add_holm(block)
            res["ph2"]["tests"][proto] = block
    if HAM_META.exists():
        hm = pd.read_csv(HAM_META)
        lesion_of = dict(zip(hm.image_id, hm.lesion_id))
        res["ham"] = {"groups": {}, "tests": {}, "n_images": int(len(hm)), "n_lesions": int(hm.lesion_id.nunique())}
        prov = ROOT / "data" / "cache" / "ham10000_512" / "provenance.json"
        if prov.exists():
            res["ham"]["n_excluded_overlap"] = len(json.loads(prov.read_text()).get("excluded_overlap", []))
        for proto in PROTOS:
            pim = {g: ham_per_image(g, proto) for g in GROUPS}
            pim = {g: v for g, v in pim.items() if v is not None}
            res["ham"]["groups"][proto] = {g: {m: ms(v[m].mean(axis=1)) for m in METRICS} for g, v in pim.items()}
            if OURS in pim:
                les = {g: by_lesion(v, lesion_of) for g, v in pim.items()}
                block = {b: compare(les[OURS], les[b]) for b in baselines if b in les}
                add_holm(block)
                res["ham"]["tests"][proto] = block
    OUT.write_text(json.dumps(res, indent=1))

    # console summary
    f = lambda d: f"{d['mean']:.2f}+/-{d['sd']:.2f}"  # noqa: E731
    for proto in PROTOS:
        print(f"== ISIC test @0.5, {proto} checkpoint")
        for g in groups:
            t = res["isic"][g].get(f"test_{proto}")
            if t:
                print(f"   {g:11s} Dice {f(t['dice'])}  NSD@2 {f(t['nsd2'])}  NSD@5 {f(t['nsd5'])}  HD95 {f(t['hd95'])}")
        for b, r in res["tests"].get(proto, {}).items():
            print(f"   ours vs {b:10s} " + " | ".join(
                f"{m} {r[m]['diff']:+.2f} [{r[m]['ci_low']:+.2f},{r[m]['ci_high']:+.2f}]" for m in TEST_METRICS))
    for proto in PROTOS:
        for b, r in res["ph2"]["tests"].get(proto, {}).items():
            print(f"== PH2 {proto}: ours vs {b:10s} " + " | ".join(
                f"{m} {r[m]['diff']:+.2f} [{r[m]['ci_low']:+.2f},{r[m]['ci_high']:+.2f}]" for m in ("dice", "nsd2", "hd95")))
    for proto in PROTOS:
        for b, r in res.get("ham", {}).get("tests", {}).get(proto, {}).items():
            print(f"== HAM10000 {proto}: ours vs {b:10s} " + " | ".join(
                f"{m} {r[m]['diff']:+.2f} [{r[m]['ci_low']:+.2f},{r[m]['ci_high']:+.2f}]" for m in ("dice", "nsd2", "hd95")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
