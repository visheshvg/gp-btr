#!/usr/bin/env python
"""Train one model. README.md lists the command of every model in the paper."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import DataConfig  # noqa: E402
from src.engine.trainer import TrainConfig, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="derive epochs so the run takes this many optimiser steps "
                         "(use to match compute between real-only and real+synthetic)")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--cache-name", default="isic2018",
                    help="preprocessing cache to train on (see scripts/make_resplit.py)")
    ap.add_argument("--aug", default="strong", choices=["none", "light", "strong"])
    ap.add_argument("--synth-dir", default=None, help="name under data/synth/ to mix in")
    ap.add_argument("--synth-limit", type=int, default=None)
    ap.add_argument("--synth-erode-px", type=int, default=0,
                    help="erode synthetic masks by N px at load time (fixed-erosion baseline)")
    ap.add_argument("--synth-keep-only", action="store_true",
                    help="use only synthetic samples that passed the quality filter")
    ap.add_argument("--train-indices", default=None,
                    help="npy of row indices restricting the real training pool")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--save-dir", default="experiments")
    ap.add_argument("--model-overrides", default="{}",
                    help="JSON dict of BANDSegConfig overrides")
    ap.add_argument("--sdt-clip", type=float, default=20.0,
                    help="truncation (px) of the signed distance target; the boundary-loss baseline uses 1024")
    ap.add_argument("--train-overrides", default="{}",
                    help="JSON dict of TrainConfig overrides (loss weights etc.)")
    args = ap.parse_args()

    data = DataConfig(
        img_size=args.img_size,
        cache_name=args.cache_name,
        aug_strength=args.aug,
        synth_dir=args.synth_dir,
        synth_limit=args.synth_limit,
        synth_keep_only=args.synth_keep_only,
        synth_erode_px=args.synth_erode_px,
        train_indices=args.train_indices,
        return_sdt=args.model.startswith("bandseg"),
        sdt_clip=args.sdt_clip,
    )
    cfg = TrainConfig(
        model=args.model,
        run_name=args.run_name,
        seed=args.seed,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        eval_every=args.eval_every,
        save_dir=args.save_dir,
        data=data,
        model_overrides=json.loads(args.model_overrides),
    )
    for k, v in json.loads(args.train_overrides).items():
        valid = {f.name for f in fields(TrainConfig)}
        if k not in valid:
            raise KeyError(f"unknown TrainConfig field '{k}'; valid: {sorted(valid)}")
        setattr(cfg, k, v)

    train(cfg)


if __name__ == "__main__":
    main()
