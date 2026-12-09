"""Statistics of the GP-BTR paper -> gp_stats.json (threshold 0.5).

Paired differences are GP-BTR minus the other model, with 95% CIs from the two-level
(seed x image) bootstrap with 10,000 resamples. Boundary metrics come from robust_gp.py, Dice and
IoU from the per-image evaluations at native resolution. NSD@2 against the seven comparators on
both datasets is Holm-corrected over 14 comparisons.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "paper" / "btr_paper05" / "analysis"))
import results05 as R  # noqa: E402
import btr_eval as E  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "gp_stats.json"
MAIN = "full"
BASELINES = ["emcad", "cto", "pointrend", "none", "segformer", "deeplabv3p", "unet"]
ABLATIONS = ["no_btr", "no_sdt", "no_pfm", "btr_only", "full_noctx", "full_noredecode"]
COUNT_CONFIGS = ["full", "full_noctx", "full_noredecode", "no_pfm", "no_sdt", "btr_only"]
ALL = [MAIN] + BASELINES + ABLATIONS
METRICS = ["dice", "iou", "nsd2", "nsd5", "hd95"]
TEST4 = ["nsd2", "nsd5", "dice", "hd95"]
SEEDS = [1337, 2024, 31415]
DATASETS = {"isic": R.isic_per_image, "ph2": R.ph2_per_image}

UNITS = HERE / "robust_units"
SURFACE = ("nsd2", "nsd5", "hd95")

CACHE: dict = {}


def units(g: str, proto: str, ds: str) -> tuple[list[str], dict]:
    """Per-image length-weighted boundary metrics (seeds x images) from robust_gp.py, image ids sorted."""
    arrs, ids0, cols = [], None, None
    for s in SEEDS:
        z = np.load(UNITS / (f"{g}__{ds}__{s}.npz" if proto == "last" else f"{g}__{ds}__{s}__best.npz"))
        ids = [str(x) for x in z["ids"]]
        assert ids0 is None or ids == ids0, (g, proto, ds, s)
        ids0, cols = ids, [str(c) for c in z["cols"]]
        arrs.append(z["data"])
    a = np.stack(arrs)
    return ids0, {c: a[:, :, j] for j, c in enumerate(cols)}


def csv_ids(g: str, proto: str, ds: str) -> list[str]:
    """Image order of results05's per-image loaders (sorted ids of the first seed's CSV)."""
    if ds == "isic":
        f = R.EXP / f"pb100_{g}_s{SEEDS[0]}" / f"perimage_test_{R.PROTOS[proto][1]}t0.5_res512.csv"
    else:
        f = R.PH2 / f"pb100_{g}_s{SEEDS[0]}_{proto}.csv"
    return sorted(pd.read_csv(f).image_id)


def pim(g: str, proto: str, ds: str) -> dict:
    k = (g, proto, ds)
    if k not in CACHE:
        v = DATASETS[ds](g, proto)
        ids, u = units(g, proto, ds)
        assert ids == csv_ids(g, proto, ds), f"image order differs: {k}"
        for m in SURFACE:
            v[f"pix_{m}"] = v[m]  # pixel-count implementation (original evaluation)
            v[m] = u[f"raw_len_{m}"]  # length-weighted reference implementation (primary)
        CACHE[k] = v
    return CACHE[k]


def cmp(a: str, b: str, proto: str, ds: str, metrics=TEST4) -> dict:
    return R.compare(pim(a, proto, ds), pim(b, proto, ds), metrics)


def two_sided(t: dict, n_boot: int = 10000) -> float:
    # +1 correction, a bootstrap p-value is never exactly 0
    k = round(t["p_boot_improve"] * n_boot)
    return min(1.0, (2 * min(k, n_boot - k) + 1) / (n_boot + 1))


def sig(t: dict) -> int:
    return 1 if t["ci_low"] > 0 else (-1 if t["ci_high"] < 0 else 0)


def main():
    S: dict = {"baselines": BASELINES, "ablations": ABLATIONS, "groups": {}}
    # ---- means, SDs and per-seed values
    for g in ALL:
        S["groups"][g] = {}
        for proto in ("last", "best"):
            for ds in DATASETS:
                v = pim(g, proto, ds)
                S["groups"][g][f"{ds}_{proto}"] = {
                    m: {"mean": float(v[m].mean(axis=1).mean()), "sd": float(v[m].mean(axis=1).std(ddof=1)),
                        "per_seed": [float(x) for x in v[m].mean(axis=1)]} for m in METRICS}
        sm = [json.loads((R.EXP / f"pb100_{g}_s{s}" / "summary.json").read_text()) for s in SEEDS]
        S["groups"][g]["best_epochs"] = [s["best"]["epoch"] + 1 for s in sm]
        S["groups"][g]["val_final_nsd2"] = [100 * s["final_epoch"]["val_nsd@2"] for s in sm]

    dev = []
    for g in ALL:
        for proto in ("last", "best"):
            for ds in DATASETS:
                _, u = units(g, proto, ds)
                dev.append(abs(float(u["raw_pix_nsd2"].mean() - pim(g, proto, ds)["pix_nsd2"].mean())))
    S["repro_pixel_nsd2_max_abs_dev"] = max(dev)

    # ---- principal endpoint: NSD@2, final epoch, 14 comparisons, Holm
    fam = [(ds, b, cmp(MAIN, b, "last", ds, ["nsd2"])["nsd2"]) for ds in DATASETS for b in BASELINES]
    hb = E.holm([two_sided(t) for _, _, t in fam])
    hw = E.holm([t["wilcoxon_p"] for _, _, t in fam])
    S["primary"] = {f"{ds}:{b}": {**t, "p_boot_two_sided": two_sided(t), "p_boot_holm": a, "wilcoxon_holm": w}
                    for (ds, b, t), a, w in zip(fam, hb, hw)}

    # ---- secondary metrics vs baselines (final epoch): effect sizes + CIs
    S["secondary"] = {f"{ds}:{b}": cmp(MAIN, b, "last", ds, ["nsd5", "dice", "hd95"]) for ds in DATASETS for b in BASELINES}

    # ---- component analysis (final epoch): full minus each ablation
    S["ablation"] = {f"{ds}:{a}": cmp(MAIN, a, "last", ds) for ds in DATASETS for a in ABLATIONS}
    # ---- controlled refinement-head comparison
    S["controls"] = {f"{ds}:{a}-{b}": cmp(a, b, "last", ds) for ds in DATASETS
                     for a, b in (("btr_only", "pointrend"), ("pointrend", "none"), ("btr_only", "none"))}

    # ---- best-validation sensitivity analysis
    S["best_vs_baselines"] = {f"{ds}:{b}": cmp(MAIN, b, "best", ds) for ds in DATASETS for b in BASELINES}

    # ---- significance counts
    S["counts"] = {}
    for proto in ("last", "best"):
        for c in COUNT_CONFIGS:
            n = {1: 0, 0: 0, -1: 0}
            deg = []
            for ds in DATASETS:
                for b in BASELINES:
                    t = cmp(c, b, proto, ds)
                    for m in TEST4:
                        s = sig(t[m])
                        n[s] += 1
                        if s < 0:
                            deg.append(f"{ds}:{b}:{m}")
            S["counts"][f"{proto}:{c}"] = {"improvement": n[1], "no_difference": n[0], "degradation": n[-1],
                                            "degradations": deg}

    # ---- checkpoint-selection statistics
    sel = {}
    for g in ALL:
        sb = S["groups"][g]["isic_best"]["nsd2"]["sd"]
        sl = S["groups"][g]["isic_last"]["nsd2"]["sd"]
        sel[g] = {"epochs": S["groups"][g]["best_epochs"], "sd_best": sb, "sd_last": sl, "ratio": sb / sl}
    ratios = [v["ratio"] for v in sel.values()]
    eps = [e for v in sel.values() for e in v["epochs"]]
    S["selection"] = {"per_group": sel, "epoch_min": min(eps), "epoch_max": max(eps),
                      "ratio_min": min(ratios), "ratio_max": max(ratios), "ratio_median": float(np.median(ratios)),
                      "n_larger": int(sum(r > 1 for r in ratios)), "n_groups": len(ratios)}

    # ---- refinement on/off on the same weights and error concentration (gpu_gp.json)
    G = json.loads((HERE / "gpu_gp.json").read_text())["units"]
    ref = {}
    for ds in DATASETS:
        for state, g in (("on", MAIN), ("off", "full_off")):
            _, u = units(g, "last", ds)
            for m, col in (("nsd2", "raw_len_nsd2"), ("nsd5", "raw_len_nsd5"), ("dice", "raw_dice"),
                           ("hd95", "raw_len_hd95")):
                vals = [float(x) for x in u[col].mean(axis=1)]
                ref[f"{ds}:{state}:{m}"] = {"mean": float(np.mean(vals)), "per_seed": vals}
    S["refinement"] = ref
    S["surface_metrics"] = "length-weighted reference implementation (DeepMind surface-distance, commit 1f805ce)"
    prof = {}
    for g in ("full", "none", "segformer"):
        e = sum(np.array(G[f"profile|{g}|{s}"]["errors"]) for s in SEEDS)
        p = sum(np.array(G[f"profile|{g}|{s}"]["pixels"]) for s in SEEDS)
        prof[g] = {"errors": e.tolist(), "pixels": p.tolist(),
                   "share_err_10": float(e[:10].sum() / e.sum()), "share_pix_10": float(p[:10].sum() / p.sum()),
                   "rate_ratio_2_vs_20": float((e[:2].sum() / p[:2].sum()) / (e[21:].sum() / p[21:].sum())),
                   "err_per_image_1_10": float(e[1:11].sum() / len(SEEDS) / 1000)}
    S["errors"] = prof
    S["cost"] = json.loads((HERE / "latency_gp.json").read_text())
    OUT.write_text(json.dumps(S, indent=1))

    # ---- console summary
    print("primary (NSD@2, final epoch, Holm over 14):")
    for k, t in S["primary"].items():
        print(f"  {k:16s} {t['diff']:+.2f} [{t['ci_low']:+.2f}, {t['ci_high']:+.2f}]  p_holm {t['p_boot_holm']:.4f}  "
              f"wilcoxon_holm {t['wilcoxon_holm']:.1e}")
    print("counts:", {k: (v["improvement"], v["no_difference"], v["degradation"]) for k, v in S["counts"].items()})
    print("selection:", {k: v for k, v in S["selection"].items() if k != "per_group"})
    print("errors:", {g: (round(100 * v["share_err_10"], 1), round(100 * v["share_pix_10"], 1),
                          round(v["rate_ratio_2_vs_20"], 1)) for g, v in prof.items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
