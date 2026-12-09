"""ISIC 2018 dataset, augmentation and optional synthetic data."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from scipy import ndimage
from torch.utils.data import Dataset

from src.utils.common import PROJECT_ROOT

cv2.setNumThreads(0)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# provenance code per sample, inference always passes REAL
PROV_REAL = 0
PROV_SYNTH = 1


@dataclass
class DataConfig:
    cache_size: int = 512
    cache_name: str = "isic2018"
    img_size: int = 512
    aug_strength: str = "strong"  # none | light | strong
    sdt_clip: float = 20.0  # truncation radius (px) of the signed distance target
    return_sdt: bool = True
    synth_dir: str | None = None
    synth_limit: int | None = None  # cap on number of synthetic pairs used
    synth_keep_only: bool = False  # restrict to indices passing the quality filter
    synth_erode_px: int = 0
    # optional subset of the real training images (npy of row indices)
    train_indices: str | None = None


def build_transform(cfg: DataConfig, train: bool) -> A.Compose:
    norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    if not train:
        ops = []
        if cfg.img_size != cfg.cache_size:
            ops.append(A.Resize(cfg.img_size, cfg.img_size, interpolation=cv2.INTER_AREA))
        return A.Compose(ops + norm)

    if cfg.aug_strength == "none":
        ops = []
        if cfg.img_size != cfg.cache_size:
            ops.append(A.Resize(cfg.img_size, cfg.img_size, interpolation=cv2.INTER_AREA))
        return A.Compose(ops + norm)

    geometric = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.10, scale_limit=0.20, rotate_limit=30,
            border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.7,
        ),
    ]
    photometric = [
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.7),
        A.OneOf([A.GaussNoise(var_limit=(5.0, 30.0)), A.GaussianBlur(blur_limit=(3, 5))], p=0.3),
    ]
    if cfg.aug_strength == "strong":
        geometric.append(
            A.OneOf(
                [
                    A.ElasticTransform(alpha=40, sigma=8, alpha_affine=8,
                                       border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
                    A.GridDistortion(num_steps=5, distort_limit=0.2,
                                     border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
                ],
                p=0.25,
            )
        )
        photometric.append(A.RandomBrightnessContrast(0.2, 0.2, p=0.3))

    resize = [A.Resize(cfg.img_size, cfg.img_size, interpolation=cv2.INTER_AREA)] \
        if cfg.img_size != cfg.cache_size else []
    return A.Compose(geometric + photometric + resize + norm)


def signed_distance_target(mask: np.ndarray, clip: float) -> np.ndarray:
    """Truncated signed distance field, normalised to [-1, 1]."""
    m = mask.astype(bool)
    if not m.any():
        return -np.ones_like(mask, dtype=np.float32)
    if m.all():
        return np.ones_like(mask, dtype=np.float32)
    inside = ndimage.distance_transform_edt(m)
    outside = ndimage.distance_transform_edt(~m)
    sdt = np.where(m, inside, -outside).astype(np.float32)
    return np.clip(sdt / clip, -1.0, 1.0)


class ISIC2018(Dataset):
    """Real ISIC 2018 Task-1 split backed by the preprocessing cache."""

    def __init__(self, split: str, cfg: DataConfig, train: bool | None = None):
        self.cfg = cfg
        self.split = split
        self.train = (split == "train") if train is None else train
        root = PROJECT_ROOT / "data" / "cache" / f"{cfg.cache_name}_{cfg.cache_size}"
        self.root = root
        self.images = np.load(root / f"{split}_images.npy", mmap_mode="r")
        self.masks = np.load(root / f"{split}_masks.npy", mmap_mode="r")
        self.meta = pd.read_csv(root / f"{split}_meta.csv")
        assert len(self.images) == len(self.masks) == len(self.meta)
        self.idx = np.arange(len(self.images))
        if cfg.train_indices and split == "train":
            p = Path(cfg.train_indices)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            self.idx = np.sort(np.load(p))
        self.tf = build_transform(cfg, self.train)

    # keep the path, not the memmap, so spawned DataLoader workers do not pickle the array
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state.pop("images", None)
        state.pop("masks", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.images = np.load(self.root / f"{self.split}_images.npy", mmap_mode="r")
        self.masks = np.load(self.root / f"{self.split}_masks.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int) -> dict:
        i = int(self.idx[k])
        img = np.array(self.images[i])
        msk = np.array(self.masks[i])
        out = self.tf(image=img, mask=msk)
        image, mask = out["image"], out["mask"]
        mask = mask.float().unsqueeze(0)
        sample = {
            "image": image,
            "mask": mask,
            "provenance": torch.tensor(PROV_REAL, dtype=torch.long),
            "index": torch.tensor(i, dtype=torch.long),
            "image_id": self.meta.image_id.iloc[i],
        }
        if self.cfg.return_sdt:
            sample["sdt"] = torch.from_numpy(
                signed_distance_target(mask[0].numpy(), self.cfg.sdt_clip)
            ).unsqueeze(0)
        return sample


class SyntheticPairs(Dataset):
    """Diffusion-generated image/mask pairs, stored in the same cache format."""

    def __init__(self, synth_dir: str | Path, cfg: DataConfig, limit: int | None = None):
        self.cfg = cfg
        d = Path(synth_dir)
        if not d.is_absolute():
            d = PROJECT_ROOT / "data" / "synth" / d
        self.dir = d
        self.images = np.load(d / "images.npy", mmap_mode="r")
        self.masks = np.load(d / "masks.npy", mmap_mode="r")
        meta_path = d / "meta.csv"
        self.meta = pd.read_csv(meta_path) if meta_path.exists() else None
        idx = np.arange(len(self.images))
        if cfg.synth_keep_only:
            keep = d / "keep_indices.npy"
            if not keep.exists():
                raise FileNotFoundError(
                    f"synth_keep_only=True but {keep} is missing; "
                    f"run src/diffusion/quality_filter.py first")
            idx = np.load(keep)
        if limit is not None and limit < len(idx):
            # deterministic subset so the volume sweep is nested, not re-sampled
            idx = idx[:limit]
        self.idx = idx
        self.tf = build_transform(cfg, train=True)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int) -> dict:
        i = int(self.idx[k])
        img = np.array(self.images[i])
        msk = np.array(self.masks[i])
        if self.cfg.synth_erode_px > 0:
            k_ = np.ones((2 * self.cfg.synth_erode_px + 1,) * 2, np.uint8)
            msk = cv2.erode(msk, k_)
        out = self.tf(image=img, mask=msk)
        image, mask = out["image"], out["mask"]
        mask = mask.float().unsqueeze(0)
        sample = {
            "image": image,
            "mask": mask,
            "provenance": torch.tensor(PROV_SYNTH, dtype=torch.long),
            "index": torch.tensor(i, dtype=torch.long),
            "image_id": f"SYN_{i:06d}",
        }
        if self.cfg.return_sdt:
            sample["sdt"] = torch.from_numpy(
                signed_distance_target(mask[0].numpy(), self.cfg.sdt_clip)
            ).unsqueeze(0)
        return sample


def build_train_dataset(cfg: DataConfig) -> Dataset:
    real = ISIC2018("train", cfg, train=True)
    if not cfg.synth_dir:
        return real
    synth = SyntheticPairs(cfg.synth_dir, cfg, limit=cfg.synth_limit)
    return torch.utils.data.ConcatDataset([real, synth])
