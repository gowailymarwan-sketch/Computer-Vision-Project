from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from . import data

SIZE = 256
CLS_SIZE = 224
TRIMAP_DIR = data.ANN_DIR / "trimaps"
OUT_DIR = Path(os.environ.get("M2_OUT", data.RESULTS_DIR / "m2"))
CKPT_DIR = OUT_DIR / "checkpoints"
FIG2_DIR = OUT_DIR / "figures"

BACKGROUND, PET, BORDER = 0, 1, 2
SEG_CLASSES = ("background", "pet", "border")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

AUG = {
    "weak": {"scale": (0.8, 1.0), "jitter": 0.0},
    "medium": {"scale": (0.5, 1.0), "jitter": 0.2},
    "strong": {"scale": (0.25, 1.0), "jitter": 0.4},
}


def trimap_to_classes(trimap: np.ndarray) -> np.ndarray:
    """Oxford trimap (1 = pet, 2 = background, 3 = border) -> 0 = background, 1 = pet, 2 = border."""
    out = np.full(trimap.shape, BACKGROUND, np.uint8)
    out[trimap == 1] = PET
    out[trimap == 3] = BORDER
    return out


def load_trimap(name: str) -> np.ndarray:
    with Image.open(TRIMAP_DIR / f"{name}.png") as im:
        return np.asarray(im)


def resize_mask(mask: np.ndarray, size: int = SIZE) -> np.ndarray:
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def cache_paths(split: str, size: int = SIZE):
    return data.CACHE_DIR / f"m2_{split}_img{size}.npy", data.CACHE_DIR / f"m2_{split}_mask{size}.npy"


def build_m2_cache(size: int = SIZE, overwrite: bool = False) -> dict:
    """Square-resized images (area interpolation) and class masks (nearest neighbour) for every split."""
    data.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    splits = data.load_splits()
    timing = {}
    for s in data.SPLITS:
        ip, mp = cache_paths(s, size)
        if ip.exists() and mp.exists() and not overwrite:
            continue
        names = splits[s].name.tolist()
        imgs = np.empty((len(names), size, size, 3), np.uint8)
        masks = np.empty((len(names), size, size), np.uint8)
        t0 = time.perf_counter()
        for i, n in enumerate(names):
            imgs[i] = data.resize(data.load_image(n), size)
            masks[i] = resize_mask(trimap_to_classes(load_trimap(n)), size)
        timing[s] = (time.perf_counter() - t0) / len(names)
        np.save(ip, imgs)
        np.save(mp, masks)
    return timing


def load_m2(split: str, size: int = SIZE, mmap: bool = True):
    ip, mp = cache_paths(split, size)
    mode = "r" if mmap else None
    return np.load(ip, mmap_mode=mode), np.load(mp, mmap_mode=mode)


def train_transform(strength: str = "medium", size: int = CLS_SIZE):
    a = AUG[strength]
    t = [v2.RandomResizedCrop(size, scale=a["scale"], antialias=True), v2.RandomHorizontalFlip()]
    if a["jitter"]:
        t.append(v2.ColorJitter(a["jitter"], a["jitter"], a["jitter"]))
    return v2.Compose(t)


def eval_transform(size: int = CLS_SIZE):
    return v2.Resize((size, size), antialias=True)


def hwc_to_chw(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)


class ImageLabelDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(hwc_to_chw(self.images[i])), int(self.labels[i])


def to_input(xb: torch.Tensor, device) -> torch.Tensor:
    """uint8 (N, 3, H, W) -> float, scaled to [0, 1] and normalised with the ImageNet mean and std."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    x = xb.to(device, non_blocking=True).float().div_(255.0)
    return (x - mean) / std


def make_loader(ds, batch_size: int, shuffle: bool, workers: int = 0, seed: int = 0, collate_fn=None):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                                       pin_memory=torch.cuda.is_available(), generator=g,
                                       persistent_workers=workers > 0, collate_fn=collate_fn)


def sync(device):
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()
