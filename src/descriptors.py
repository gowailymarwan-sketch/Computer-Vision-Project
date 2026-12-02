"""Handcrafted descriptors implemented from scratch with NumPy.

Allowed library use: OpenCV colour conversion (RGB->grey, RGB->HSV) and ``np.bincount`` for
histogram counting.  No ready-made descriptor function (skimage.feature.*, cv2.HOGDescriptor)
is used.

Every public ``*_features`` function takes an image (RGB uint8, or grey for the texture /
gradient families) and returns a 1-D float32 vector.  The matching ``*_names`` function returns
one ``(name, how_computed)`` tuple per column, in the same order, for the feature dictionary.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# ============================================================================ settings
RGB_BINS = 16           # per-channel colour histogram bins
HUE_BINS = 18           # 20 degrees per hue bin
LBP_SETTINGS = [        # (P neighbours, radius R, grid) ; grid=1 means whole image only
    (8, 1.0, 1),
    (8, 1.0, 4),
    (16, 2.0, 1),
]
GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0, 45, 90, 135)
GLCM_STATS = ("contrast", "homogeneity", "energy", "correlation", "entropy")
HOG_CELLS = 8           # cells per side -> cell size = image_size / 8 (16 px at 128)
HOG_BLOCK = 2           # block = 2x2 cells, stride 1 cell
HOG_BINS = 9            # unsigned orientations, 20 degrees each
POOL_GRID = 2           # pooled HOG: 2x2 regions + 1 global region


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


# ============================================================================ Family A: colour


def _moments(x: np.ndarray) -> np.ndarray:
    """mean, std, skewness, excess kurtosis of each column of x (N, C) -> (C, 4)."""
    x = x.astype(np.float64)
    mu = x.mean(0)
    d = x - mu
    var = (d**2).mean(0)
    sd = np.sqrt(var)
    safe = np.where(sd > 1e-12, sd, 1.0)
    skew = np.where(sd > 1e-12, (d**3).mean(0) / safe**3, 0.0)
    kurt = np.where(sd > 1e-12, (d**4).mean(0) / safe**4 - 3.0, 0.0)
    return np.stack([mu, sd, skew, kurt], 1)


def rgb_to_hsv01(img: np.ndarray) -> np.ndarray:
    """HSV with H, S, V all scaled to [0, 1] (H = degrees / 360)."""
    hsv = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] % 360.0) / 360.0
    return hsv


def colour_features(img: np.ndarray) -> np.ndarray:
    rgb = img.reshape(-1, 3).astype(np.float64) / 255.0
    hsv = rgb_to_hsv01(img).reshape(-1, 3)
    mom = np.concatenate([_moments(rgb).ravel(), _moments(hsv).ravel()])
    q = (img.reshape(-1, 3).astype(np.int64) * RGB_BINS) // 256
    hists = [np.bincount(q[:, c], minlength=RGB_BINS) / q.shape[0] for c in range(3)]
    hq = np.minimum((hsv[:, 0] * HUE_BINS).astype(np.int64), HUE_BINS - 1)
    hue = np.bincount(hq, minlength=HUE_BINS) / hq.size
    return np.concatenate([mom, *hists, hue]).astype(np.float32)


def colour_names():
    out = []
    stats = {"mean": "mean", "std": "standard deviation", "skew": "skewness E[(x-mu)^3]/sd^3",
             "kurt": "excess kurtosis E[(x-mu)^4]/sd^4 - 3"}
    for space, chans in (("RGB", "RGB"), ("HSV", "HSV")):
        for c in chans:
            for s, d in stats.items():
                scale = "x/255" if space == "RGB" else ("hue degrees/360" if c == "H" else "[0,1]")
                out.append((f"colour_{space}_{c}_{s}", f"{d} of channel {c} ({space}, {scale}) over all pixels"))
    for c in "RGB":
        for b in range(RGB_BINS):
            lo, hi = b * 256 // RGB_BINS, (b + 1) * 256 // RGB_BINS - 1
            out.append((f"colour_hist_{c}_bin{b:02d}", f"fraction of pixels with {c} in [{lo},{hi}] ({RGB_BINS}-bin histogram)"))
    for b in range(HUE_BINS):
        w = 360 // HUE_BINS
        out.append((f"colour_hue_bin{b:02d}", f"fraction of pixels with hue in [{b*w},{(b+1)*w}) degrees ({HUE_BINS}-bin hue histogram)"))
    return out


# ============================================================================ Family B: LBP


def _bilinear_shift(g: np.ndarray, dy: float, dx: float, pad: int) -> np.ndarray:
    """Sample padded image g at (y+dy, x+dx) for every original pixel (bilinear)."""
    H, W = g.shape[0] - 2 * pad, g.shape[1] - 2 * pad
    y0, x0 = int(np.floor(dy)), int(np.floor(dx))
    fy, fx = dy - y0, dx - x0

    def s(oy, ox):
        return g[pad + oy: pad + oy + H, pad + ox: pad + ox + W]

    if fy < 1e-9 and fx < 1e-9:
        return s(y0, x0)
    return ((1 - fy) * (1 - fx) * s(y0, x0) + (1 - fy) * fx * s(y0, x0 + 1)
            + fy * (1 - fx) * s(y0 + 1, x0) + fy * fx * s(y0 + 1, x0 + 1))


def lbp_codes(gray: np.ndarray, P: int = 8, R: float = 1.0) -> np.ndarray:
    """Rotation-invariant *uniform* LBP code per pixel (values 0..P+1).

    Neighbour p sits at angle 2*pi*p/P on a circle of radius R (bilinear interpolation).
    Uniform patterns (<= 2 circular 0/1 transitions) get code = number of 1-bits (0..P);
    all non-uniform patterns share code P+1.
    """
    g = gray.astype(np.float32)
    pad = int(np.ceil(R)) + 1
    gp = np.pad(g, pad, mode="edge")
    bits = np.empty((P,) + g.shape, np.uint8)
    for p in range(P):
        a = 2 * np.pi * p / P
        dy, dx = np.round(-R * np.sin(a), 6), np.round(R * np.cos(a), 6)
        bits[p] = _bilinear_shift(gp, dy, dx, pad) >= g - 1e-4
    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = bits.sum(0)
    return np.where(transitions <= 2, ones, P + 1).astype(np.int64)


def lbp_histogram(codes: np.ndarray, P: int) -> np.ndarray:
    return np.bincount(codes.ravel(), minlength=P + 2) / codes.size


def lbp_features(img: np.ndarray) -> np.ndarray:
    gray = to_gray(img)
    feats, cache = [], {}
    for P, R, grid in LBP_SETTINGS:
        if (P, R) not in cache:
            cache[(P, R)] = lbp_codes(gray, P, R)
        codes = cache[(P, R)]
        if grid == 1:
            feats.append(lbp_histogram(codes, P))
        else:
            H, W = codes.shape
            ys = np.linspace(0, H, grid + 1).astype(int)
            xs = np.linspace(0, W, grid + 1).astype(int)
            for i in range(grid):
                for j in range(grid):
                    feats.append(lbp_histogram(codes[ys[i]:ys[i + 1], xs[j]:xs[j + 1]], P))
    return np.concatenate(feats).astype(np.float32)


def lbp_names():
    out = []
    for P, R, grid in LBP_SETTINGS:
        cells = [(None, None)] if grid == 1 else [(i, j) for i in range(grid) for j in range(grid)]
        for i, j in cells:
            where = "whole image" if i is None else f"cell (row {i}, col {j}) of a {grid}x{grid} grid"
            tag = "full" if i is None else f"g{grid}_r{i}c{j}"
            for c in range(P + 2):
                kind = f"uniform pattern with {c} ones" if c <= P else "all non-uniform patterns"
                out.append((f"lbp_P{P}R{int(R)}_{tag}_code{c:02d}",
                            f"fraction of pixels in {where} whose rotation-invariant uniform LBP(P={P},R={R:g}) code is {c} ({kind})"))
    return out


# ============================================================================ Family B: GLCM


def glcm(q: np.ndarray, dy: int, dx: int, levels: int = GLCM_LEVELS) -> np.ndarray:
    """Symmetric, normalised grey-level co-occurrence matrix for offset (dy, dx)."""
    H, W = q.shape
    ys, ye = max(0, -dy), H - max(0, dy)
    xs, xe = max(0, -dx), W - max(0, dx)
    a = q[ys:ye, xs:xe]
    b = q[ys + dy:ye + dy, xs + dx:xe + dx]
    m = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    m = m + m.T
    s = m.sum()
    return m / s if s > 0 else m


def glcm_stats(p: np.ndarray) -> np.ndarray:
    L = p.shape[0]
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    contrast = np.sum(p * (i - j) ** 2)
    homogeneity = np.sum(p / (1.0 + (i - j) ** 2))
    energy = np.sqrt(np.sum(p**2))
    mi, mj = np.sum(i * p), np.sum(j * p)
    si = np.sqrt(np.sum(p * (i - mi) ** 2))
    sj = np.sqrt(np.sum(p * (j - mj) ** 2))
    correlation = np.sum(p * (i - mi) * (j - mj)) / (si * sj) if si > 1e-12 and sj > 1e-12 else 1.0
    nz = p[p > 0]
    entropy = -np.sum(nz * np.log2(nz))
    return np.array([contrast, homogeneity, energy, correlation, entropy])


ANGLE_OFFSETS = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}


def glcm_features(img: np.ndarray) -> np.ndarray:
    gray = to_gray(img)
    q = (gray.astype(np.int64) * GLCM_LEVELS) // 256
    out = []
    for d in GLCM_DISTANCES:
        for a in GLCM_ANGLES:
            uy, ux = ANGLE_OFFSETS[a]
            out.append(glcm_stats(glcm(q, uy * d, ux * d)))
    return np.concatenate(out).astype(np.float32)


def glcm_names():
    desc = {
        "contrast": "sum p(i,j)(i-j)^2",
        "homogeneity": "sum p(i,j)/(1+(i-j)^2)",
        "energy": "sqrt(sum p(i,j)^2)",
        "correlation": "sum p(i,j)(i-mu_i)(j-mu_j)/(sd_i sd_j)",
        "entropy": "-sum p(i,j) log2 p(i,j)",
    }
    out = []
    for d in GLCM_DISTANCES:
        for a in GLCM_ANGLES:
            for s in GLCM_STATS:
                out.append((f"glcm_d{d}_a{a}_{s}",
                            f"{s} = {desc[s]} of the symmetric normalised GLCM ({GLCM_LEVELS} grey levels, distance {d}, angle {a} deg)"))
    return out


# ============================================================================ Family C: HOG


def gradients(gray: np.ndarray):
    """Centred [-1, 0, 1] differences (edge replicated). Returns magnitude, unsigned angle in [0,180)."""
    g = np.pad(gray.astype(np.float32), 1, mode="edge")
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    return mag, ang


def cell_histograms(gray: np.ndarray, n_cells: int = HOG_CELLS, n_bins: int = HOG_BINS) -> np.ndarray:
    """(n_cells, n_cells, n_bins) magnitude-weighted orientation histograms.

    Each pixel votes into its two nearest orientation bins (linear interpolation in angle).
    """
    mag, ang = gradients(gray)
    H, W = gray.shape
    cell = H // n_cells
    H2, W2 = cell * n_cells, (W // n_cells) * n_cells
    cw = W2 // n_cells
    mag, ang = mag[:H2, :W2], ang[:H2, :W2]
    width = 180.0 / n_bins
    pos = ang / width - 0.5
    b0 = np.floor(pos).astype(np.int64)
    w1 = pos - b0
    b0 %= n_bins
    b1 = (b0 + 1) % n_bins
    cy = (np.arange(H2) // cell)[:, None]
    cx = (np.arange(W2) // cw)[None, :]
    cid = (cy * n_cells + cx) * n_bins
    n = n_cells * n_cells * n_bins
    hist = (np.bincount((cid + b0).ravel(), (mag * (1 - w1)).ravel(), minlength=n)
            + np.bincount((cid + b1).ravel(), (mag * w1).ravel(), minlength=n))
    return hist.reshape(n_cells, n_cells, n_bins)


def block_normalise(hist: np.ndarray, block: int = HOG_BLOCK, eps: float = 1e-6, clip: float = 0.2) -> np.ndarray:
    """L2-Hys normalisation of overlapping block x block cell groups (stride 1 cell).

    Returns (n_by, n_bx, block, block, n_bins).
    """
    win = sliding_window_view(hist, (block, block), axis=(0, 1))       # (by, bx, bins, b, b)
    win = np.moveaxis(win, 2, -1)                                        # (by, bx, b, b, bins)
    shp = win.shape
    v = win.reshape(shp[0], shp[1], -1)
    v = v / np.sqrt(np.sum(v**2, -1, keepdims=True) + eps**2)
    v = np.minimum(v, clip)
    v = v / np.sqrt(np.sum(v**2, -1, keepdims=True) + eps**2)
    return v.reshape(shp)


def hog_features(img: np.ndarray) -> np.ndarray:
    blocks = block_normalise(cell_histograms(to_gray(img)))
    return blocks.ravel().astype(np.float32)


def pooled_hog_from_blocks(blocks: np.ndarray, grid: int = POOL_GRID) -> np.ndarray:
    """Lower-dimensional HOG: average every cell's normalised histograms (over the blocks that
    contain it), then average-pool cells over a grid x grid layout plus the whole image."""
    by, bx, b, _, nb = blocks.shape
    nc = by + b - 1
    acc = np.zeros((nc, nc, nb))
    cnt = np.zeros((nc, nc, 1))
    for i in range(b):
        for j in range(b):
            acc[i:i + by, j:j + bx] += blocks[:, :, i, j]
            cnt[i:i + by, j:j + bx] += 1
    cells = acc / cnt
    edges = np.linspace(0, nc, grid + 1).astype(int)
    out = [cells[edges[r]:edges[r + 1], edges[c]:edges[c + 1]].mean((0, 1)) for r in range(grid) for c in range(grid)]
    out.append(cells.mean((0, 1)))
    return np.concatenate(out)


def pooled_hog_features(img: np.ndarray) -> np.ndarray:
    blocks = block_normalise(cell_histograms(to_gray(img)))
    return pooled_hog_from_blocks(blocks).astype(np.float32)


def _bin_range(k):
    w = 180 // HOG_BINS
    return f"[{k*w},{(k+1)*w}) deg"


def hog_names():
    nb = HOG_CELLS - HOG_BLOCK + 1
    out = []
    for by in range(nb):
        for bx in range(nb):
            for i in range(HOG_BLOCK):
                for j in range(HOG_BLOCK):
                    for k in range(HOG_BINS):
                        out.append((f"hog_b{by}_{bx}_c{i}{j}_o{k}",
                                    f"L2-Hys normalised gradient-magnitude vote for orientation bin {k} {_bin_range(k)} "
                                    f"of cell ({by+i},{bx+j}) inside block ({by},{bx}); {HOG_CELLS}x{HOG_CELLS} cells, "
                                    f"{HOG_BLOCK}x{HOG_BLOCK}-cell blocks, stride 1 cell"))
    return out


def pooled_hog_names():
    out = []
    regions = [(f"r{r}c{c}", f"region (row {r}, col {c}) of a {POOL_GRID}x{POOL_GRID} grid")
               for r in range(POOL_GRID) for c in range(POOL_GRID)] + [("global", "the whole image")]
    for tag, where in regions:
        for k in range(HOG_BINS):
            out.append((f"phog_{tag}_o{k}",
                        f"mean block-normalised HOG value of orientation bin {k} {_bin_range(k)} over the cells of {where}"))
    return out


# ============================================================================ all handcrafted

FAMILIES = ("colour", "lbp", "glcm", "hog", "phog")
NAME_FUNCS = {"colour": colour_names, "lbp": lbp_names, "glcm": glcm_names, "hog": hog_names, "phog": pooled_hog_names}


def handcrafted_features(img: np.ndarray) -> dict:
    """All five handcrafted blocks for one RGB uint8 image (grey + gradients computed once)."""
    gray = to_gray(img)
    blocks = block_normalise(cell_histograms(gray))
    return {
        "colour": colour_features(img),
        "lbp": lbp_features(gray),
        "glcm": glcm_features(gray),
        "hog": blocks.ravel().astype(np.float32),
        "phog": pooled_hog_from_blocks(blocks).astype(np.float32),
    }


def handcrafted_dims() -> dict:
    return {f: len(NAME_FUNCS[f]()) for f in FAMILIES}


# ============================================================================ visualisation helpers


def hog_glyph_image(gray: np.ndarray, n_cells: int = HOG_CELLS, n_bins: int = HOG_BINS) -> np.ndarray:
    """Render a classic HOG 'star' image: one line per orientation bin in each cell."""
    hist = cell_histograms(gray, n_cells, n_bins)
    H = gray.shape[0]
    cell = H // n_cells
    canvas = np.zeros((cell * n_cells, cell * n_cells), np.float32)
    hmax = hist.max() + 1e-9
    for r in range(n_cells):
        for c in range(n_cells):
            cy, cx = r * cell + cell // 2, c * cell + cell // 2
            for k in range(n_bins):
                theta = np.deg2rad((k + 0.5) * 180 / n_bins + 90)  # edge is normal to gradient
                dx, dy = np.cos(theta) * cell / 2, np.sin(theta) * cell / 2
                cv2.line(canvas, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)),
                         float(hist[r, c, k] / hmax), 1)
    return canvas
