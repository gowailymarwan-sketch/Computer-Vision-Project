"""Method 3: Bag of Visual Words over SIFT descriptors.

* Keypoints are detected and described with OpenCV SIFT on the 224x224 grey image.
* The vocabulary is k-means (scikit-learn MiniBatchKMeans, k-means++ init, fixed seed) fitted on
  a random subsample of at most 200 descriptors per TRAIN image only.
* Every descriptor of an image is assigned to its nearest visual word (vectorised NumPy
  distances) and the word counts are L1-normalised.  Images with no keypoint get all-zeros.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

MAX_PER_IMAGE = 200


def sift_descriptors(images224: np.ndarray, progress: bool = True):
    """List of (n_i, 128) float32 SIFT descriptor arrays and list of keypoints counts; time/img."""
    sift = cv2.SIFT_create()
    out = []
    it = range(len(images224))
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="sift")
    t0 = time.perf_counter()
    for i in it:
        gray = cv2.cvtColor(np.asarray(images224[i]), cv2.COLOR_RGB2GRAY)
        _, d = sift.detectAndCompute(gray, None)
        out.append(np.zeros((0, 128), np.float32) if d is None else d.astype(np.float32))
    return out, (time.perf_counter() - t0) / len(images224)


def sample_descriptors(desc_list, max_per_image: int = MAX_PER_IMAGE, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for d in desc_list:
        if len(d) > max_per_image:
            d = d[rng.choice(len(d), max_per_image, replace=False)]
        parts.append(d)
    return np.concatenate(parts)


def fit_vocabulary(sample: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3,
                         max_iter=100, init="k-means++")
    km.fit(sample)
    return km.cluster_centers_.astype(np.float32)


def assign_words(desc: np.ndarray, centres: np.ndarray, c2: np.ndarray | None = None) -> np.ndarray:
    if c2 is None:
        c2 = (centres**2).sum(1)
    d2 = c2[None, :] - 2.0 * desc @ centres.T            # ||d||^2 is constant per row
    return np.argmin(d2, axis=1)


def bovw_histograms(desc_list, centres: np.ndarray) -> np.ndarray:
    k = len(centres)
    c2 = (centres**2).sum(1)
    H = np.zeros((len(desc_list), k), np.float32)
    for i, d in enumerate(desc_list):
        if len(d):
            h = np.bincount(assign_words(d, centres, c2), minlength=k).astype(np.float32)
            H[i] = h / h.sum()
    return H
