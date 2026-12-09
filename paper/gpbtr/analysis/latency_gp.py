"""Parameters, GFLOPs, latency and training time of every model -> latency_gp.json.

Batch 1, 512 x 512, bf16 autocast, 50 warm-up passes and 300 timed passes on an idle GPU.
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.models.registry import build_model  # noqa: E402

EXP = ROOT / "experiments"
OUT = Path(__file__).resolve().parent / "latency_gp.json"
GROUPS = ["full", "emcad", "cto", "pointrend", "none", "segformer", "deeplabv3p", "unet",
          "no_btr", "no_sdt", "no_pfm", "btr_only", "full_noctx", "full_noredecode"]
SEEDS = [1337, 2024, 31415]


def build(group: str):
    cfg = json.loads((EXP / f"pb100_{group}_s1337" / "config.json").read_text())["config"]
    return build_model(cfg["model"], pretrained=False, img_size=512, **cfg.get("model_overrides", {}))


def latency(m, x, warm=50, reps=300) -> dict:
    ts = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(warm):
            m(x)
        torch.cuda.synchronize()
        for _ in range(reps):
            t0 = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": st.median(ts), "mean_ms": st.mean(ts), "sd_ms": st.stdev(ts), "reps": reps}


def train_time(group: str) -> float:
    t = []
    for s in SEEDS:
        h = json.loads((EXP / f"pb100_{group}_s{s}" / "history.json").read_text())
        t += [e["time_s"] for e in h[1:]]
    return st.median(t)


def main():
    torch.backends.cudnn.benchmark = True
    x = torch.randn(1, 3, 512, 512, device="cuda")
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "batch": 1, "size": 512,
           "precision": "bf16 autocast", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for g in GROUPS:
        m = build(g).cuda().eval()
        params = sum(p.numel() for p in m.parameters()) / 1e6
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(x)
        r = {"params_M": params, "gflops": fc.get_total_flops() / 1e9, **latency(m, x),
             "train_s_per_epoch": train_time(g)}
        if hasattr(m, "cfg") and getattr(m.cfg, "use_btr", False):
            m.cfg.use_btr = False  # same weights, refinement skipped
            r["refinement_off"] = latency(m, x)
            m.cfg.use_btr = True
        res["models"][g] = r
        print(f"{g:16s} {params:6.2f} M  {r['gflops']:6.1f} GFLOPs  {r['median_ms']:6.2f} ms (sd {r['sd_ms']:.2f})  "
              f"train {r['train_s_per_epoch']:.1f} s/epoch"
              + (f"  | refinement off {r['refinement_off']['median_ms']:.2f} ms" if "refinement_off" in r else ""),
              flush=True)
        del m
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
