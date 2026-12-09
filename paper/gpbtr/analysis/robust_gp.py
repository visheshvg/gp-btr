"""Length-weighted boundary metrics (DeepMind surface-distance) for every model -> robust_gp.json.

Raw and post-processed masks, ISIC 2018 test and PH2 at 512 x 512, final-epoch weights at
threshold 0.5. One cached file per unit in robust_units/.

  python paper/gpbtr/analysis/robust_gp.py             run or resume
  python paper/gpbtr/analysis/robust_gp.py --summary   statistics from the cached units
"""
from __future__ import annotations

import argparse
import ctypes
import json
import msvcrt
import os
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "surface-distance"))
warnings.filterwarnings("ignore", category=DeprecationWarning)
import surface_distance as SD  # noqa: E402
from src.utils.metrics import surface_metrics  # noqa: E402

HERE = Path(__file__).resolve().parent
UNITS = HERE / "robust_units"
OUT = HERE / "robust_gp.json"
EXP = ROOT / "experiments"
STATE_DIR = EXP / "_gpbtr_robust"
LOG = STATE_DIR / "run.log"
PAUSE_REQ = STATE_DIR / "PAUSE_REQUESTED"
LOCK = STATE_DIR / "runner.lock"
SEEDS = [1337, 2024, 31415]
MAIN = "full"
BASELINES = ["emcad", "cto", "pointrend", "none", "segformer", "deeplabv3p", "unet"]
CONFIGS = ["full_off", "btr_only", "no_btr", "no_pfm", "no_sdt", "full_noctx", "full_noredecode"]
ABLATIONS = ["full_noctx", "full_noredecode", "no_pfm", "no_sdt", "btr_only", "no_btr"]
GROUPS = [MAIN] + BASELINES + CONFIGS
DATASETS = ("isic", "ph2")
SIZE = 512
DIAG = float(np.hypot(SIZE, SIZE))
EIGHT = np.ones((3, 3), bool)
CROSS = ndimage.generate_binary_structure(2, 1)
VARIANTS = ("raw", "pp")
IMPLS = ("pix", "len")
COLS = ["cc", "lenratio_pix", "lenratio_len"] + [
    f"{v}_{m}" for v in VARIANTS
    for m in ("dice", "pix_nsd2", "pix_nsd5", "pix_hd95", "len_nsd2", "len_nsd5", "len_hd95")]
PROCS = max(2, min(16, (os.cpu_count() or 8) - 4))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(msg: str = "") -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        for ln in str(msg).split("\n"):
            line = f"{now()} | {ln}"
            print(line, flush=True)
            fh.write(line + "\n")


def acquire_lock():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK, "a+")
    fh.seek(0)
    try:
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        return fh
    except OSError:
        fh.close()
        return None


def keep_awake(on: bool) -> None:
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
    except Exception:  # noqa: BLE001
        pass


def follow() -> None:
    if LOG.exists():
        print(LOG.read_text(encoding="utf-8"), end="", flush=True)
    pos = LOG.stat().st_size if LOG.exists() else 0
    print("(following the job, this terminal only watches, pause with --pause)", flush=True)
    while True:
        time.sleep(1.0)
        if LOG.exists() and LOG.stat().st_size > pos:
            with LOG.open("r", encoding="utf-8") as fh:
                fh.seek(pos)
                print(fh.read(), end="", flush=True)
                pos = fh.tell()
        probe = acquire_lock()
        if probe is not None:
            probe.close()
            print("\n(the job is not running)", flush=True)
            return


def postprocess(m: np.ndarray) -> np.ndarray:
    """Identical to postproc_gp.py."""
    lab, n = ndimage.label(m, EIGHT)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    m = ndimage.binary_fill_holes(m)
    return ndimage.median_filter(m.astype(np.uint8), size=5).astype(bool)


def boundary_len(m: np.ndarray) -> int:
    return int((m & ~ndimage.binary_erosion(m, CROSS, border_value=0)).sum())


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def len_metrics(m: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, float]:
    """DeepMind reference implementation. An empty prediction gets HD95 = image diagonal."""
    sd = SD.compute_surface_distances(gt, m, (1.0, 1.0))
    n2 = SD.compute_surface_dice_at_tolerance(sd, 2.0)
    n5 = SD.compute_surface_dice_at_tolerance(sd, 5.0)
    hd = SD.compute_robust_hausdorff(sd, 95)
    lg, lp = float(np.sum(sd["surfel_areas_gt"])), float(np.sum(sd["surfel_areas_pred"]))
    return 100 * n2, 100 * n5, (hd if np.isfinite(hd) else DIAG), lp / max(lg, 1e-9)


def image_task(t: tuple) -> list[float]:
    pb, gb = t
    m = np.unpackbits(pb, count=SIZE * SIZE).reshape(SIZE, SIZE).astype(bool)
    gt = np.unpackbits(gb, count=SIZE * SIZE).reshape(SIZE, SIZE).astype(bool)
    head = [float(ndimage.label(m, EIGHT)[1]), boundary_len(m) / max(boundary_len(gt), 1)]
    vals, lratio = [], None
    for v, mm in (("raw", m), ("pp", postprocess(m))):
        s = surface_metrics(mm, gt, nsd_tolerances=(2.0, 5.0))
        n2, n5, hd, lr = len_metrics(mm, gt)
        lratio = lr if v == "raw" else lratio
        vals += [100 * dice(mm, gt), 100 * s["nsd@2"], 100 * s["nsd@5"], s["hd95"], n2, n5, hd]
    return head + [lratio] + vals


def _init_worker() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)


CKPT = "last"  # --best uses the best-validation checkpoints


def unit_path(g: str, ds: str, s: int, ck: str | None = None) -> Path:
    ck = ck or CKPT
    return UNITS / (f"{g}__{ds}__{s}.npz" if ck == "last" else f"{g}__{ds}__{s}__{ck}.npz")


def ground_truth(ds: str):
    import pandas as pd
    root = ROOT / "data" / "cache" / ("ph2_512" if ds == "ph2" else "isic2018_512")
    masks = np.load(root / "test_masks.npy", mmap_mode="r")
    row = {iid: i for i, iid in enumerate(pd.read_csv(root / "test_meta.csv").image_id)}
    return masks, row


def predict(g: str, s: int, ds: str):
    import torch
    from torch.utils.data import DataLoader
    from src.data.dataset import DataConfig, ISIC2018
    from src.engine.evaluate import load_run, predict_probs
    run = MAIN if g == "full_off" else g
    model, cfg, _ = load_run(EXP / f"pb100_{run}_s{s}", CKPT, disable_refinement=(g == "full_off"))
    if g == "full_off":
        assert model.cfg.use_btr is False
    extra = {"return_sdt": False, "cache_name": "ph2" if ds == "ph2" else "isic2018", "cache_size": SIZE,
             "img_size": cfg["data"].get("img_size", SIZE)}
    ld = DataLoader(ISIC2018("test", DataConfig(**{**cfg["data"], **extra}), train=False), batch_size=8,
                    num_workers=0)
    prob, ids = predict_probs(model, ld)
    del model
    torch.cuda.empty_cache()
    return prob.astype(np.float16), list(ids)  # float16 as in btr_eval.predict (main evaluation)


def run_units() -> bool:
    UNITS.mkdir(parents=True, exist_ok=True)
    groups = GROUPS if CKPT == "last" else [g for g in GROUPS if g != "full_off"]
    allu = [(g, ds, s) for ds in DATASETS for g in groups for s in SEEDS]
    todo = [u for u in allu if not unit_path(*u).exists()]
    say(f"{len(allu) - len(todo)} of {len(allu)} units already cached; {len(todo)} to compute "
        f"({PROCS} CPU workers for the metrics)")
    if not todo:
        return True
    gts = {ds: ground_truth(ds) for ds in DATASETS}
    t_all = time.time()
    with Pool(PROCS, initializer=_init_worker) as pool:
        for k, (g, ds, s) in enumerate(todo, 1):
            if PAUSE_REQ.exists():
                PAUSE_REQ.unlink(missing_ok=True)
                say(f"PAUSED before unit {k}/{len(todo)}. Run the script again to resume; nothing is lost.")
                return False
            t0 = time.time()
            prob, ids = predict(g, s, ds)
            order = np.argsort(ids)
            ids = [ids[i] for i in order]
            masks, row = gts[ds]
            tasks = [(np.packbits(prob[i] >= 0.5), np.packbits(np.asarray(masks[row[iid]]).astype(bool)))
                     for i, iid in zip(order, ids)]
            del prob
            t1 = time.time()
            arr = np.asarray(pool.map(image_task, tasks, chunksize=8), dtype=np.float64)
            tmp = unit_path(g, ds, s).with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=np.array(ids), data=arr, cols=np.array(COLS))
            tmp.replace(unit_path(g, ds, s))
            c = {n: arr[:, j].mean() for j, n in enumerate(COLS)}
            eta = (time.time() - t_all) / k * (len(todo) - k) / 60
            say(f"[{k:2d}/{len(todo)}] {g:15s} {ds:4s} seed {s:5d} | NSD@2 raw pix {c['raw_pix_nsd2']:5.2f} "
                f"len {c['raw_len_nsd2']:5.2f} | pp pix {c['pp_pix_nsd2']:5.2f} len {c['pp_len_nsd2']:5.2f} | "
                f"Dice {c['raw_dice']:5.2f} | comps {c['cc']:4.1f} | infer {t1 - t0:3.0f}s metrics "
                f"{time.time() - t1:3.0f}s | ETA {eta:4.0f} min")
    return True


def load_units() -> dict:
    D, ref = {}, {}
    for ds in DATASETS:
        for g in GROUPS:
            arrs = []
            for s in SEEDS:
                z = np.load(unit_path(g, ds, s), allow_pickle=False)
                ids = [str(x) for x in z["ids"]]
                assert ref.setdefault(ds, ids) == ids, f"image order differs: {g} {ds} {s}"
                assert [str(x) for x in z["cols"]] == COLS
                arrs.append(z["data"])
            A = np.stack(arrs)  # (seeds, images, columns)
            D[(g, ds)] = {c: A[:, :, j] for j, c in enumerate(COLS)}
    return D


def paired_seed_bootstrap(A: np.ndarray, B: np.ndarray, n_boot: int = 10000, seed: int = 0,
                          lower_better: bool = False) -> dict:
    """A and B come from the same weights (e.g. refinement on/off), so the images are resampled
    and the seeds jointly for A and B.
    """
    rng = np.random.default_rng(seed)
    S, n = A.shape
    sign = -1.0 if lower_better else 1.0
    D = A - B
    boot = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n) / n
        boot[b] = sign * (D[rng.integers(0, S, S)] @ w).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(sign * D.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_boot_improve": float((boot > 0).mean()), "per_seed": [float(sign * D[s].mean()) for s in range(S)],
            "n_images": int(n)}


def two_sided(t: dict, n_boot: int = 10000) -> float:
    # +1 correction, a bootstrap p-value is never exactly 0
    k = round(t["p_boot_improve"] * n_boot)
    return min(1.0, (2 * min(k, n_boot - k) + 1) / (n_boot + 1))


def summarise() -> dict:
    sys.path.insert(0, str(ROOT / "scripts" / "btr_plan"))
    import btr_eval as E
    D = load_units()
    boot = E.two_level_bootstrap
    lower = lambda m: m.endswith("hd95")  # noqa: E731
    res = {"about": __doc__.split("\n\n")[1], "n_images": {ds: int(D[(MAIN, ds)]["raw_dice"].shape[1])
                                                           for ds in DATASETS},
           "means": {}, "primary": {}, "secondary": {}, "refine": {}, "head": {}, "pr_vs_bb": {},
           "ablation": {}, "repro": {}, "empty_pred": {}}
    for (g, ds), d in D.items():
        res["means"][f"{g}:{ds}"] = {c: {"mean": float(v.mean(axis=1).mean()), "sd": float(v.mean(axis=1).std(ddof=1)),
                                          "per_seed": [float(x) for x in v.mean(axis=1)]} for c, v in d.items()}
        res["empty_pred"][f"{g}:{ds}"] = int((d["cc"] == 0).sum())
    for v in VARIANTS:
        for impl in IMPLS:
            key = f"{v}_{impl}"
            fam = []
            for ds in DATASETS:
                a = D[(MAIN, ds)]
                for b in BASELINES:
                    bb = D[(b, ds)]
                    t = boot(a[f"{v}_{impl}_nsd2"], bb[f"{v}_{impl}_nsd2"])
                    fam.append((f"{ds}:{b}", t))
                    res["secondary"].setdefault(key, {})[f"{ds}:{b}"] = {
                        m: boot(a[f"{v}_{impl}_{m}"], bb[f"{v}_{impl}_{m}"], lower_better=lower(m))
                        for m in ("nsd5", "hd95")}
            hb = E.holm([two_sided(t) for _, t in fam])
            hw = E.holm([t["wilcoxon_p"] for _, t in fam])
            res["primary"][key] = {k: {**t, "p_two": two_sided(t), "p_holm": a_, "wilcoxon_holm": w_}
                                   for (k, t), a_, w_ in zip(fam, hb, hw)}
            for ds in DATASETS:
                a, off = D[(MAIN, ds)], D[("full_off", ds)]
                bo, pr, bb = D[("btr_only", ds)], D[("pointrend", ds)], D[("none", ds)]
                ms = ("nsd2", "nsd5", "hd95")
                res["refine"].setdefault(key, {})[ds] = {
                    m: paired_seed_bootstrap(a[f"{v}_{impl}_{m}"], off[f"{v}_{impl}_{m}"], lower_better=lower(m))
                    for m in ms}
                res["head"].setdefault(key, {})[ds] = {
                    m: boot(bo[f"{v}_{impl}_{m}"], pr[f"{v}_{impl}_{m}"], lower_better=lower(m)) for m in ms}
                res["head"][key][f"{ds}:full"] = {
                    m: boot(a[f"{v}_{impl}_{m}"], pr[f"{v}_{impl}_{m}"], lower_better=lower(m)) for m in ms}
                res["pr_vs_bb"].setdefault(key, {})[ds] = {
                    m: boot(pr[f"{v}_{impl}_{m}"], bb[f"{v}_{impl}_{m}"], lower_better=lower(m)) for m in ms}
                for c in ABLATIONS:
                    res["ablation"].setdefault(key, {})[f"{ds}:{c}"] = {
                        "nsd2": boot(D[(c, ds)][f"{v}_{impl}_nsd2"], a[f"{v}_{impl}_nsd2"])}
        for ds in DATASETS:  # Dice does not depend on the implementation
            a, off = D[(MAIN, ds)], D[("full_off", ds)]
            res["refine"][f"{v}_pix"][ds]["dice"] = paired_seed_bootstrap(a[f"{v}_dice"], off[f"{v}_dice"])
            res["head"][f"{v}_pix"][ds]["dice"] = boot(D[("btr_only", ds)][f"{v}_dice"], D[("pointrend", ds)][f"{v}_dice"])
            for c in ABLATIONS:
                res["ablation"][f"{v}_pix"][f"{ds}:{c}"]["dice"] = boot(D[(c, ds)][f"{v}_dice"], a[f"{v}_dice"])
    gp = json.loads((HERE / "gp_stats.json").read_text())
    pp = json.loads((HERE / "postproc_gp.json").read_text())
    rep = {}
    for k, t in res["primary"]["raw_pix"].items():
        ref = gp["primary"].get(k) if isinstance(gp.get("primary"), dict) else None
        if isinstance(ref, dict) and "diff" in ref:
            rep[f"raw:{k}"] = round(t["diff"] - ref["diff"], 4)
    for k, t in res["primary"]["pp_pix"].items():
        if k in pp["primary_pp"]:
            rep[f"pp:{k}"] = round(t["diff"] - pp["primary_pp"][k]["diff"], 4)
    res["repro"] = {"max_abs_diff": max([abs(x) for x in rep.values()], default=None), "diffs": rep}
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT)
    return res


def report(res: dict) -> None:
    M = res["means"]
    say("")
    say("================ SUMMARY (final epoch, threshold 0.5, mean over 3 seeds) ================")
    say(f"{'model':16s} | {'ISIC NSD@2: raw pix  raw len   pp pix   pp len':46s} | PH2 NSD@2: raw pix  raw len   pp pix   pp len")
    for g in GROUPS:
        row = []
        for ds in DATASETS:
            row.append("  ".join(f"{M[f'{g}:{ds}'][c]['mean']:7.2f}" for c in
                                 ("raw_pix_nsd2", "raw_len_nsd2", "pp_pix_nsd2", "pp_len_nsd2")))
        say(f"{g:16s} | {'':10s}{row[0]:36s} | {'':10s}{row[1]}")
    for key in ("raw_pix", "raw_len", "pp_pix", "pp_len"):
        P = res["primary"][key]
        nsig = sum(t["p_holm"] < 0.05 for t in P.values())
        say(f"primary NSD@2 [{key}]: Holm-significant {nsig}/14 | " +
            "  ".join(f"{k.split(':')[0][0].upper()}:{k.split(':')[1]} {t['diff']:+.2f} (p {t['p_holm']:.3f})" for k, t in P.items()))
    for key in ("raw_pix", "raw_len", "pp_pix", "pp_len"):
        for ds in DATASETS:
            r, h = res["refine"][key][ds]["nsd2"], res["head"][key][ds]["nsd2"]
            say(f"[{key}] {ds:4s} refinement on-off {r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
                f"(per seed {', '.join(f'{x:+.2f}' for x in r['per_seed'])}) | BTR-only - PointRend "
                f"{h['diff']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]")
    say(f"reproduction of the paper's numbers (max |difference|): {res['repro']['max_abs_diff']}")
    say(f"empty predictions: { {k: v for k, v in res['empty_pred'].items() if v} }")
    say(f"wrote {OUT}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--pause", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--best", action="store_true", help="score the best-validation checkpoints instead")
    a = ap.parse_args()
    global CKPT
    CKPT = "best" if a.best else "last"
    if a.pause:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        PAUSE_REQ.write_text(now())
        print("pause requested: the job stops after the current unit")
        return 0
    if a.follow:
        follow()
        return 0
    lock = acquire_lock()
    if lock is None:
        print("Already running in another window, following its log instead.")
        follow()
        return 0
    keep_awake(True)
    try:
        if not a.summary:
            say("=" * 100)
            say("GP-BTR boundary metrics: post-processed and raw masks, length-weighted implementation"
                + (", best-validation checkpoints" if CKPT == "best" else ""))
            if not run_units():
                return 0
        if CKPT == "best":
            gp = json.loads((HERE / "gp_stats.json").read_text())
            dev = {}
            for ds in DATASETS:
                for g in [x for x in GROUPS if x != "full_off"]:
                    v = np.stack([np.load(unit_path(g, ds, s))["data"] for s in SEEDS])
                    m = v[:, :, COLS.index("raw_pix_nsd2")].mean()
                    dev[f"{g}:{ds}"] = round(float(m - gp["groups"][g][f"{ds}_best"]["nsd2"]["mean"]), 3)
            say(f"best-val reproduction of the pixel-count NSD@2 means (re-run minus paper): {dev}")
            say(f"max |difference| = {max(abs(x) for x in dev.values())}")
            say("ALL DONE (best-validation units)")
            return 0
        say("computing statistics (two-level bootstrap, 10,000 resamples) ...")
        report(summarise())
        say("ALL DONE")
    except Exception as e:  # noqa: BLE001
        import traceback
        say("ERROR: " + "".join(traceback.format_exception(e)))
        return 1
    finally:
        keep_awake(False)
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
