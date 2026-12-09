"""PH2 zero-shot evaluation at threshold 0.5, one CSV per checkpoint.

  python paper/btr_paper05/analysis/ph2_05.py [--groups ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "btr_plan"))
import btr_eval as E  # noqa: E402

OUT = ROOT / "experiments" / "_paper05" / "ph2"
SEEDS = [1337, 2024, 31415]
WHICH = ["best", "last"]
ALL_GROUPS = ["btr_only", "pointrend", "no_pfm", "full", "no_sdt", "no_btr", "none", "segformer",
              "deeplabv3p", "unet"]


def trained(group: str) -> bool:
    return all((ROOT / "experiments" / f"pb100_{group}_s{s}" / "last.pt").exists() for s in SEEDS)


def score_run(run: str, which: str) -> None:
    f = OUT / f"{run}_{which}.csv"
    if f.exists():
        return
    area, near, row = E.ph2_cache()
    prob, ids = E.predict(ROOT / "experiments" / run, which, "test", cache_name="ph2")
    df = E.score(prob, ids, area, near, row, {"t05": 0.5}, E.native_gt("ph2"))
    tmp = f.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(f)
    print(f"[ph2] {run:26s} {which:4s} Dice {100 * df['t05|native|dice'].mean():.2f}  "
          f"NSD@2 {100 * df['t05|area|nsd@2'].mean():.2f}  HD95 {df['t05|area|hd95'].mean():.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    groups = [g for g in (args.groups or ALL_GROUPS) if trained(g)]
    todo = [(f"pb100_{g}_s{s}", w) for g in groups for s in SEEDS for w in WHICH]
    left = [t for t in todo if not (OUT / f"{t[0]}_{t[1]}.csv").exists()]
    print(f"[ph2] {len(todo)} checkpoints, {len(todo) - len(left)} already done, {len(left)} to go", flush=True)
    for run, which in left:
        score_run(run, which)
    print("[ph2] complete", flush=True)


if __name__ == "__main__":
    main()
