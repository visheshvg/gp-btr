"""Build the resized cache of ISIC 2018 Task 1 under data/cache/isic2018_<size>/.

  python src/data/preprocess.py --size 512
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.common import PROJECT_ROOT, get_logger  # noqa: E402

cv2.setNumThreads(0)

RAW_DIR = PROJECT_ROOT / "data" / "isic2018"

SPLITS = {
    "train": ("ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1_Training_GroundTruth"),
    "val": ("ISIC2018_Task1-2_Validation_Input", "ISIC2018_Task1_Validation_GroundTruth"),
    "test": ("ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth"),
}


def list_split(split: str) -> list[tuple[str, Path, Path]]:
    img_dir, gt_dir = (RAW_DIR / d for d in SPLITS[split])
    items = []
    for p in sorted(img_dir.glob("ISIC_*.jpg")):
        iid = p.stem
        gt = gt_dir / f"{iid}_segmentation.png"
        if not gt.exists():
            raise FileNotFoundError(f"missing ground truth for {iid}: {gt}")
        items.append((iid, p, gt))
    return items


def _process(args):
    iid, img_path, gt_path, size = args
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"failed to read {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise RuntimeError(f"failed to read {gt_path}")
    if gt.shape[:2] != img.shape[:2]:
        raise RuntimeError(f"shape mismatch {iid}: img {img.shape[:2]} gt {gt.shape[:2]}")

    h, w = img.shape[:2]
    # INTER_AREA for downscaling, masks are area-resampled and thresholded at 0.5
    img_r = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    gt_f = (gt > 127).astype(np.float32)
    gt_r = cv2.resize(gt_f, (size, size), interpolation=cv2.INTER_AREA)
    gt_r = (gt_r >= 0.5).astype(np.uint8)
    return iid, img_r, gt_r, h, w, float(gt_f.mean())


def build_split(split: str, size: int, out_dir: Path, workers: int, log) -> None:
    items = list_split(split)
    n = len(items)
    log.info(f"{split}: {n} image/mask pairs -> {size}x{size}")

    out_dir.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(
        out_dir / f"{split}_images.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3)
    )
    masks = np.lib.format.open_memmap(
        out_dir / f"{split}_masks.npy", mode="w+", dtype=np.uint8, shape=(n, size, size)
    )
    rows = []
    tasks = [(iid, ip, gp, size) for iid, ip, gp in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (iid, img_r, gt_r, h, w, frac) in enumerate(ex.map(_process, tasks, chunksize=8)):
            images[i] = img_r
            masks[i] = gt_r
            rows.append({"image_id": iid, "orig_h": h, "orig_w": w, "lesion_frac": frac})
            if (i + 1) % 250 == 0:
                log.info(f"  {split} {i + 1}/{n}")
    images.flush()
    masks.flush()
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{split}_meta.csv", index=False)
    log.info(
        f"  {split} done. lesion fraction mean={df.lesion_frac.mean():.4f} "
        f"min={df.lesion_frac.min():.4f} max={df.lesion_frac.max():.4f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / "data" / "cache" / f"isic2018_{args.size}"
    log = get_logger("preprocess", PROJECT_ROOT / "experiments" / "preprocess.log")
    log.info(f"cache dir: {out_dir}")
    for split in args.splits:
        build_split(split, args.size, out_dir, args.workers, log)
    log.info("PREPROCESS_COMPLETE")


if __name__ == "__main__":
    main()
