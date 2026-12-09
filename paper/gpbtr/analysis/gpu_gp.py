"""Errors by distance to the boundary, qualitative maps and refinement on/off -> gpu_gp.json.

Full model, final-epoch weights, threshold 0.5, inference only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "btr_plan"))
import btr_eval as E  # noqa: E402
from src.data.dataset import DataConfig, ISIC2018  # noqa: E402
from src.engine.evaluate import load_run, predict_probs  # noqa: E402
from src.utils.metrics import compute_all, error_distance_profile  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "gpu_gp.json"
QUAL = HERE / "qual"
EXP = ROOT / "experiments"
SEEDS = [1337, 2024, 31415]
THR = 0.5
CKPT = "last"
OURS = "full"
PROFILE_GROUPS = (OURS, "none", "segformer")
QUANTILES = (0.10, 0.50, 0.90, 0.97)


def load() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save(res: dict) -> None:
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT)


def loader(cfg, dataset: str):
    extra = {"return_sdt": False}
    if dataset == "ph2":
        extra.update(cache_name="ph2", cache_size=512, img_size=cfg["data"].get("img_size", 512))
    return DataLoader(ISIC2018("test", DataConfig(**{**cfg["data"], **extra}), train=False),
                      batch_size=8, num_workers=0)


def predict(group: str, seed: int, dataset: str = "isic", off: bool = False):
    model, cfg, _ = load_run(EXP / f"pb100_{group}_s{seed}", CKPT, disable_refinement=off)
    prob, ids = predict_probs(model, loader(cfg, dataset))
    del model
    torch.cuda.empty_cache()
    return prob, list(ids)


def picks() -> dict:
    csv = f"perimage_test_{CKPT}_t0.5_res512.csv"
    a = pd.read_csv(EXP / f"pb100_{OURS}_s1337" / csv).set_index("image_id")
    b = pd.read_csv(EXP / "pb100_segformer_s1337" / csv).set_index("image_id")
    d = (a["nsd@2"] - b["nsd@2"]).sort_values(kind="stable")
    out = {}
    for q in QUANTILES:
        iid = d.index[int(round(q * (len(d) - 1)))]
        out[iid] = {"quantile": q, "nsd2_ours": float(a.loc[iid, "nsd@2"]),
                    "nsd2_segformer": float(b.loc[iid, "nsd@2"])}
    return out


def units() -> list[tuple]:
    u = [("profile", g, s) for g in PROFILE_GROUPS for s in SEEDS]
    u += [("refine", ds, s, st) for ds in ("isic", "ph2") for s in SEEDS for st in ("on", "off")]
    return u


def key(u: tuple) -> str:
    return "|".join(str(x) for x in u)


def run_profile(res: dict, g: str, s: int) -> str:
    area, row, _ = E.isic_cache("test")
    sel = res["qualitative"]
    prob, ids = predict(g, s)
    acc = None
    for i, iid in enumerate(ids):
        h = error_distance_profile(prob[i] >= THR, np.asarray(area[row[iid]]).astype(bool))
        acc = h if acc is None else acc + h
        if s == 1337 and iid in sel:
            np.save(QUAL / f"{g}__{iid}.npy", prob[i].astype(np.float16))
    res["units"][key(("profile", g, s))] = {"errors": acc[:, 0].tolist(), "pixels": acc[:, 1].tolist()}
    near = acc[1:11, 0].sum() / max(acc[1:11, 1].sum(), 1)
    return f"error rate 1-10 px from border {100 * near:.2f}%  (errors there {int(acc[1:11, 0].sum()):,})"


def run_refine(res: dict, ds: str, s: int, st: str) -> str:
    if ds == "ph2":
        area, _, row = E.ph2_cache()
    else:
        area, row, _ = E.isic_cache("test")
    prob, ids = predict(OURS, s, ds, off=(st == "off"))
    rows = [compute_all(prob[i] >= THR, np.asarray(area[row[iid]]).astype(bool)) for i, iid in enumerate(ids)]
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("dice", "hd95", "nsd@2", "nsd@5")}
    res["units"][key(("refine", ds, s, st))] = agg
    return (f"Dice {100 * agg['dice']:.2f}  NSD@2 {100 * agg['nsd@2']:.2f}  "
            f"NSD@5 {100 * agg['nsd@5']:.2f}  HD95 {agg['hd95']:.2f}")


def summary(res: dict) -> None:
    U = res["units"]
    print("\n================ SUMMARY (full model, final epoch, threshold 0.5) ================", flush=True)
    for ds, name in (("isic", "ISIC 2018 test"), ("ph2", "PH2 zero-shot")):
        on = [U[f"refine|{ds}|{s}|on"]["nsd@2"] * 100 for s in SEEDS]
        off = [U[f"refine|{ds}|{s}|off"]["nsd@2"] * 100 for s in SEEDS]
        print(f"  {name:15s} NSD@2 refinement ON {np.mean(on):6.2f}   OFF {np.mean(off):6.2f}   "
              f"drop {np.mean(on) - np.mean(off):+.2f}   per seed ON {np.round(on, 2)} OFF {np.round(off, 2)}",
              flush=True)
    base = None
    for g in PROFILE_GROUPS:
        acc = sum(np.array([U[f"profile|{g}|{s}"]["errors"], U[f"profile|{g}|{s}"]["pixels"]]).T for s in SEEDS)
        e = acc[:, 0] / 3
        band, far = e[1:11].sum(), e[40:].sum()
        if base is None:
            base = (band, far)
        print(f"  errors/image-set  {g:10s}  1-10 px: {band:12,.0f}   >=40 px: {far:12,.0f}   "
              f"total: {e.sum():12,.0f}", flush=True)
    print("  qualitative picks:", ", ".join(f"q{v['quantile']:.2f}={k}" for k, v in res["qualitative"].items()),
          flush=True)


def main():
    QUAL.mkdir(parents=True, exist_ok=True)
    res = load()
    res.setdefault("units", {})
    if "qualitative" not in res:
        res["qualitative"] = picks()
        save(res)
    todo = [u for u in units() if key(u) not in res["units"]]
    total = len(units())
    print(f"[gpu_gp] {total} units: {total - len(todo)} already done, {len(todo)} to go "
          f"(checkpoint = {CKPT}, threshold = {THR})", flush=True)
    for n, u in enumerate(todo, 1):
        t0 = time.time()
        if u[0] == "profile":
            label = f"errors-by-distance  {u[1]:10s} seed {u[2]}"
            msg = run_profile(res, u[1], u[2])
        else:
            label = f"refinement {u[3]:3s}  {u[1]:4s}  full  seed {u[2]}"
            msg = run_refine(res, u[1], u[2], u[3])
        save(res)
        print(f"[gpu_gp] ({total - len(todo) + n}/{total}) {label}: {msg}   [{time.time() - t0:.0f}s]", flush=True)
    summary(res)
    print("[gpu_gp] complete", flush=True)


if __name__ == "__main__":
    main()
