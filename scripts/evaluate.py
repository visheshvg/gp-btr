#!/usr/bin/env python
"""Evaluate finished runs on the ISIC 2018 test split, or zero-shot on an external cache.

  python scripts/evaluate.py experiments/pb100_full_s1337
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine.evaluate import evaluate_external, evaluate_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--all", type=Path, default=None, help="evaluate every run under this dir")
    ap.add_argument("--split", default="test")
    ap.add_argument("--external", default=None,
                    help="cache name under data/cache/ for zero-shot external eval, e.g. ph2_256")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--no-tune-threshold", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--which", default="best", choices=["best", "last", "last_ema"],
                    help="checkpoint to score: val-selected (best) or final epoch (last)")
    args = ap.parse_args()

    runs = list(args.runs)
    if args.all:
        runs += sorted(p.parent for p in args.all.glob("*/summary.json"))
    runs = [r for r in runs if (r / "best.pt").exists()]
    if not runs:
        print("no runs found")
        return

    tag = args.external or (f"{args.split}{'_tta' if args.tta else ''}"
                            f"{'' if args.which == 'best' else '_' + args.which}")
    for r in runs:
        if args.skip_existing and (r / f"eval_{tag}.json").exists():
            print(f"[skip] {r.name}")
            continue
        if args.external:
            try:
                o = evaluate_external(r, args.external, tta=args.tta, batch_size=args.batch_size)
                a = o["aggregate"]
                print(f"{r.name:32s} [{args.external}] dice={a['dice']:.4f} iou={a['iou']:.4f} "
                      f"hd95={a['hd95']:.2f} nsd@2={a['nsd@2']:.3f}")
            except Exception as e:
                print(f"{r.name:32s} FAILED: {type(e).__name__}: {e}")
            continue
        try:
            out = evaluate_run(r, split=args.split, tta=args.tta,
                               tune_threshold=not args.no_tune_threshold,
                               batch_size=args.batch_size, which=args.which)
            for t, res in out["results"].items():
                n = res["native"]
                s = res["res512"]
                print(f"{r.name:32s} [{t}] native dice={n['dice']:.4f} iou={n['iou']:.4f} | "
                      f"512 dice={s['dice']:.4f} hd95={s['hd95']:.2f} nsd@2={s['nsd@2']:.3f}")
        except Exception as e:
            import traceback
            print(f"{r.name:32s} FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
