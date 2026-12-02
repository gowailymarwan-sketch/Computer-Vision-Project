"""Preprocessing implemented from scratch (NumPy).  Only colour conversion uses OpenCV.

Pipeline order used everywhere:  resize -> filter -> contrast -> intensity normalisation.
Resizing comes from the image cache (``src.data``); all other steps operate on an RGB uint8
image and return an RGB uint8 image so every descriptor sees the same data type.

Contrast and normalisation are applied to the *intensity* (V channel of HSV) only, so the
hue of the pet is not changed and colour features stay meaningful.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# --------------------------------------------------------------------------- kernels


def mean_kernel(size: int = 3) -> np.ndarray:
    return np.full((size, size), 1.0 / (size * size), np.float32)


def gaussian_kernel(sigma: float = 1.0, size: int | None = None) -> np.ndarray:
    if size is None:
        size = 2 * int(np.ceil(2 * sigma)) + 1  # +-2 sigma
    r = size // 2
    ax = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-(ax**2) / (2 * sigma**2))
    k = np.outer(g, g)
    return (k / k.sum()).astype(np.float32)


# --------------------------------------------------------------------------- filtering


def _pad(img: np.ndarray, r: int) -> np.ndarray:
    pad = [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode="reflect")


def convolve(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D correlation of every channel with ``kernel`` (reflect padding, same size output)."""
    kh, kw = kernel.shape
    assert kh == kw and kh % 2 == 1
    x = _pad(img.astype(np.float32), kh // 2)
    win = sliding_window_view(x, (kh, kw), axis=(0, 1))  # (H, W, [C], kh, kw)
    out = np.tensordot(win, kernel, axes=([-2, -1], [0, 1]))
    return out


def mean_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    return _to_uint8(convolve(img, mean_kernel(size)))


def gaussian_filter(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return _to_uint8(convolve(img, gaussian_kernel(sigma)))


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    x = _pad(img, size // 2)
    win = sliding_window_view(x, (size, size), axis=(0, 1))
    return np.median(win, axis=(-2, -1)).astype(img.dtype)


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- histograms / contrast


def histogram(channel: np.ndarray, bins: int = 256) -> np.ndarray:
    """Own 256-bin histogram of a uint8 channel (counting via np.bincount)."""
    return np.bincount(channel.ravel(), minlength=bins)[:bins]


def equalise_channel(ch: np.ndarray) -> np.ndarray:
    """Classic histogram equalisation: map each grey level through the normalised CDF."""
    h = histogram(ch)
    cdf = np.cumsum(h).astype(np.float64)
    nz = cdf[cdf > 0]
    cdf_min = nz[0] if nz.size else 0.0
    denom = cdf[-1] - cdf_min
    if denom <= 0:
        return ch.copy()
    lut = np.clip(np.rint((cdf - cdf_min) / denom * 255.0), 0, 255).astype(np.uint8)
    return lut[ch]


def stretch_channel(ch: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Linear contrast stretching between the low/high percentiles (found from own histogram)."""
    h = histogram(ch)
    cum = np.cumsum(h)
    lo = int(np.searchsorted(cum, low_pct / 100.0 * ch.size, side="right"))   # first level above low %
    hi = int(np.searchsorted(cum, high_pct / 100.0 * ch.size, side="left"))   # first level reaching high %
    if hi <= lo:
        return ch.copy()
    out = (ch.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return _to_uint8(out)


def normalise_channel(ch: np.ndarray, target_mean: float = 128.0, target_std: float = 48.0) -> np.ndarray:
    """Per-image intensity normalisation: z-score, then fixed mean/std, clipped to [0, 255]."""
    x = ch.astype(np.float32)
    sd = x.std()
    if sd < 1e-6:
        return np.full_like(ch, int(target_mean))
    return _to_uint8((x - x.mean()) / sd * target_std + target_mean)


def _apply_on_value(img: np.ndarray, fn) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = fn(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def hist_equalise(img: np.ndarray) -> np.ndarray:
    return _apply_on_value(img, equalise_channel)


def contrast_stretch(img: np.ndarray) -> np.ndarray:
    return _apply_on_value(img, stretch_channel)


def intensity_normalise(img: np.ndarray) -> np.ndarray:
    return _apply_on_value(img, normalise_channel)


# --------------------------------------------------------------------------- pipeline

FILTERS = {
    "none": lambda x: x,
    "mean3": lambda x: mean_filter(x, 3),
    "gauss1": lambda x: gaussian_filter(x, 1.0),
    "median3": lambda x: median_filter(x, 3),
}
CONTRASTS = {"none": lambda x: x, "histeq": hist_equalise, "stretch": contrast_stretch}
NORMS = {"none": lambda x: x, "intensity": intensity_normalise}

BASELINE = {"size": 128, "filter": "none", "contrast": "none", "norm": "none"}


def preprocess(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Apply filter -> contrast -> normalisation to an already-resized RGB uint8 image."""
    out = FILTERS[cfg.get("filter", "none")](img)
    out = CONTRASTS[cfg.get("contrast", "none")](out)
    out = NORMS[cfg.get("norm", "none")](out)
    return out


def describe(cfg: dict) -> str:
    return f"{cfg['size']}x{cfg['size']}, filter={cfg['filter']}, contrast={cfg['contrast']}, norm={cfg['norm']}"
