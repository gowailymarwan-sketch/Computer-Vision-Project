"""Batch extraction of handcrafted features, feature-matrix I/O and the feature dictionary."""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import date

import numpy as np

from . import descriptors as D
from . import preprocessing as P
from .data import FEAT_DIR

# --------------------------------------------------------------------------- extraction


def _extract_chunk(images: np.ndarray, cfg: dict):
    out = {f: [] for f in D.FAMILIES}
    t_pre = t_feat = 0.0
    fam_t = {f: 0.0 for f in D.FAMILIES}
    for img in images:
        t0 = time.perf_counter()
        x = P.preprocess(img, cfg)
        t1 = time.perf_counter()
        feats = D.handcrafted_features(x)
        t_pre += t1 - t0
        t_feat += time.perf_counter() - t1
        for f in D.FAMILIES:
            out[f].append(feats[f])
    return {f: np.stack(v) for f, v in out.items()}, t_pre, t_feat


def extract_handcrafted(images: np.ndarray, cfg: dict, n_jobs: int = 4, chunk: int = 64):
    """Preprocess + extract all handcrafted families for a stack of resized RGB images.

    Returns (dict family -> (N, d) float32, timing dict with per-image seconds of single-core
    work for preprocessing and for feature extraction, and the wall-clock time per image).
    """
    from joblib import Parallel, delayed

    t0 = time.perf_counter()
    chunks = [np.asarray(images[s:s + chunk]) for s in range(0, len(images), chunk)]
    res = Parallel(n_jobs=n_jobs)(delayed(_extract_chunk)(c, cfg) for c in chunks)
    wall = time.perf_counter() - t0
    feats = {f: np.concatenate([r[0][f] for r in res]) for f in D.FAMILIES}
    n = len(images)
    timing = {"preprocess_s": sum(r[1] for r in res) / n, "extract_s": sum(r[2] for r in res) / n,
              "wall_s": wall / n}
    return feats, timing


def time_families(images: np.ndarray, cfg: dict, n: int = 100) -> dict:
    """Single-core seconds per image for each handcrafted family separately (n images)."""
    fns = {"colour": D.colour_features, "lbp": D.lbp_features, "glcm": D.glcm_features,
           "hog": D.hog_features, "phog": D.pooled_hog_features}
    imgs = [P.preprocess(np.asarray(images[i]), cfg) for i in range(min(n, len(images)))]
    out = {}
    for f, fn in fns.items():
        t0 = time.perf_counter()
        for x in imgs:
            fn(x)
        out[f] = (time.perf_counter() - t0) / len(imgs)
    return out


# --------------------------------------------------------------------------- matrices


def save_matrix(method: str, split: str, X: np.ndarray, y: np.ndarray | None = None):
    FEAT_DIR.mkdir(exist_ok=True)
    np.save(FEAT_DIR / f"X_{method}_{split}.npy", X.astype(np.float32))
    if y is not None:
        np.save(FEAT_DIR / f"y_{split}.npy", y.astype(np.int64))


def load_matrix(method: str, split: str):
    return np.load(FEAT_DIR / f"X_{method}_{split}.npy"), np.load(FEAT_DIR / f"y_{split}.npy")


# --------------------------------------------------------------------------- dictionary


def build_feature_dictionary(blocks: list[dict], path=None) -> dict:
    """blocks: list of {method, family, preprocessing, resolution, names: [(name, how)]}.

    Columns are numbered in the order given, which is the column order of X_all_*.npy;
    ``index_in_method`` is the column inside the method's own matrix.
    """
    feats = []
    method_count: dict = {}
    for b in blocks:
        for name, how in b["names"]:
            m = b["method"]
            feats.append({
                "index": len(feats),
                "index_in_method": method_count.get(m, 0),
                "name": name,
                "method": m,
                "family": b["family"],
                "computation": how,
                "preprocessing": b["preprocessing"],
                "resolution": b["resolution"],
            })
            method_count[m] = method_count.get(m, 0) + 1
    out = {
        "schema_version": "1.0",
        "created": date.today().isoformat(),
        "dataset": "Oxford-IIIT Pet (37 breeds)",
        "row_order": "rows of X_<method>_<split>.npy follow the lines of splits/<split>.txt",
        "n_features": len(feats),
        "methods": {m: {"n_features": c, "matrix": f"X_{m}_<split>.npy"} for m, c in method_count.items()},
        "features": feats,
    }
    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return out


# --------------------------------------------------------------------------- hardware


def hardware_info() -> dict:
    import psutil

    cpu = platform.processor()
    try:
        import subprocess
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                           capture_output=True, text=True, timeout=20)
        if r.stdout.strip():
            cpu = r.stdout.strip()
    except Exception:
        pass
    import torch
    return {
        "cpu": cpu,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "gpu": "none (CPU only)" if not torch.cuda.is_available() else torch.cuda.get_device_name(0),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pid_rss_gb": round(psutil.Process(os.getpid()).memory_info().rss / 1e9, 2),
    }
