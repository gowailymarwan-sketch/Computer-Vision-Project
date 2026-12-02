"""Dataset access, TRAIN/VAL/TEST splits and resized-image caches for Oxford-IIIT Pet.

Splits
------
* TRAIN / VAL : the official ``trainval.txt`` list split 80/20, stratified by breed (seed 42).
* TEST        : the official ``test.txt`` list, untouched.

The split index files are written to ``splits/{train,val,test}.txt``.  Every line is
``<image_name> <label 0..36> <breed name>``.  Every array in ``cache/`` and ``features/`` is
stored in exactly the row order of these files, so row ``i`` of any matrix for split ``s``
is the image on line ``i`` of ``splits/s.txt``.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
ANN_DIR = DATA_DIR / "annotations"
SPLIT_DIR = ROOT / "splits"
CACHE_DIR = ROOT / "cache"
FEAT_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

SPLITS = ("train", "val", "test")
SEED = 42
CACHE_SIZES = (224, 128, 96, 64)


def _read_official_list(fname: str) -> pd.DataFrame:
    rows = []
    with open(ANN_DIR / fname, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            name, class_id, species, _breed_id = line.split()
            rows.append((name, int(class_id) - 1, name.rsplit("_", 1)[0], int(species)))
    return pd.DataFrame(rows, columns=["name", "label", "breed", "species"])


def make_splits(val_fraction: float = 0.2, seed: int = SEED, overwrite: bool = False) -> dict:
    """Create stratified TRAIN/VAL from trainval and keep the official TEST list."""
    SPLIT_DIR.mkdir(exist_ok=True)
    if not overwrite and all((SPLIT_DIR / f"{s}.txt").exists() for s in SPLITS):
        return load_splits()
    trainval = _read_official_list("trainval.txt")
    test = _read_official_list("test.txt")
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for label in sorted(trainval.label.unique()):
        idx = np.flatnonzero(trainval.label.values == label)
        idx = rng.permutation(idx)
        n_val = int(round(len(idx) * val_fraction))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    splits = {
        "train": trainval.iloc[sorted(train_idx)].reset_index(drop=True),
        "val": trainval.iloc[sorted(val_idx)].reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    for s, df in splits.items():
        df[["name", "label", "breed"]].to_csv(SPLIT_DIR / f"{s}.txt", sep=" ", header=False, index=False)
    return splits


def load_splits() -> dict:
    out = {}
    for s in SPLITS:
        out[s] = pd.read_csv(SPLIT_DIR / f"{s}.txt", sep=" ", header=None, names=["name", "label", "breed"])
    return out


def class_names() -> list[str]:
    df = _read_official_list("trainval.txt")
    return df.drop_duplicates("label").sort_values("label").breed.tolist()


def load_image(name: str) -> np.ndarray:
    """Load one image as RGB uint8 (some files are PNG/GIF/CMYK in disguise; PIL handles them)."""
    with Image.open(IMG_DIR / f"{name}.jpg") as im:
        return np.asarray(im.convert("RGB"))


def resize(img: np.ndarray, size: int) -> np.ndarray:
    """Square resize (aspect ratio not preserved, so the whole pet is kept). Area interpolation."""
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def build_image_cache(sizes=CACHE_SIZES, overwrite: bool = False) -> dict:
    """Decode every image once and store square-resized uint8 copies: cache/{split}_{size}.npy.

    Returns the mean decode+resize time per image (seconds).
    """
    CACHE_DIR.mkdir(exist_ok=True)
    splits = load_splits()
    todo = [s for s in SPLITS if overwrite or not all((CACHE_DIR / f"{s}_{z}.npy").exists() for z in sizes)]
    timing = {}
    for s in todo:
        names = splits[s].name.tolist()
        arrays = {z: np.empty((len(names), z, z, 3), np.uint8) for z in sizes}
        t0 = time.perf_counter()
        for i, n in enumerate(names):
            img = load_image(n)
            for z in sizes:
                arrays[z][i] = resize(img, z)
        timing[s] = (time.perf_counter() - t0) / len(names)
        for z in sizes:
            np.save(CACHE_DIR / f"{s}_{z}.npy", arrays[z])
    return timing


def load_cached(split: str, size: int, mmap: bool = False) -> np.ndarray:
    return np.load(CACHE_DIR / f"{split}_{size}.npy", mmap_mode="r" if mmap else None)


def labels(split: str) -> np.ndarray:
    return load_splits()[split].label.values.astype(np.int64)
