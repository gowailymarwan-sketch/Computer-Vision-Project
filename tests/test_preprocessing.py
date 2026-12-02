import numpy as np
import pytest

from src import preprocessing as P

rng = np.random.default_rng(2)


def test_kernels_sum_to_one():
    assert P.mean_kernel(3).sum() == pytest.approx(1.0)
    g = P.gaussian_kernel(1.0)
    assert g.shape == (5, 5) and g.sum() == pytest.approx(1.0)
    assert g[2, 2] == g.max()


def test_convolution_matches_naive():
    img = rng.integers(0, 256, (12, 10, 3)).astype(np.float32)
    k = rng.random((3, 3)).astype(np.float32)
    out = P.convolve(img, k)
    pad = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    ref = np.zeros_like(img)
    for y in range(12):
        for x in range(10):
            ref[y, x] = (pad[y:y + 3, x:x + 3] * k[:, :, None]).sum((0, 1))
    np.testing.assert_allclose(out, ref, rtol=1e-4)


def test_filters_keep_constant_image():
    img = np.full((16, 16, 3), 77, np.uint8)
    for name, fn in P.FILTERS.items():
        np.testing.assert_array_equal(fn(img), img, err_msg=name)


def test_median_removes_salt_noise():
    img = np.full((16, 16, 3), 50, np.uint8)
    img[5, 5] = 255
    assert P.median_filter(img)[5, 5, 0] == 50
    assert P.mean_filter(img)[5, 5, 0] > 50      # mean filter only spreads it


def test_histogram_counts():
    ch = np.array([[0, 0, 255], [3, 3, 3]], np.uint8)
    h = P.histogram(ch)
    assert h.sum() == 6 and h[0] == 2 and h[3] == 3 and h[255] == 1


def test_equalisation_spreads_range():
    ch = rng.integers(100, 140, (64, 64)).astype(np.uint8)
    eq = P.equalise_channel(ch)
    assert eq.min() == 0 and eq.max() == 255
    # monotonic mapping
    order = np.argsort(ch.ravel(), kind="stable")
    assert np.all(np.diff(eq.ravel()[order].astype(int)) >= 0)


def test_stretch_maps_percentiles():
    ch = rng.integers(60, 180, (64, 64)).astype(np.uint8)
    st = P.stretch_channel(ch, 0, 100)
    assert st.min() == 0 and st.max() == 255


def test_normalisation_mean_std():
    ch = rng.normal(80, 10, (64, 64)).clip(0, 255).astype(np.uint8)
    out = P.normalise_channel(ch).astype(float)
    assert out.mean() == pytest.approx(128, abs=1.5)
    assert out.std() == pytest.approx(48, abs=1.5)


def test_pipeline_shapes():
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    cfg = {"size": 64, "filter": "gauss1", "contrast": "histeq", "norm": "intensity"}
    out = P.preprocess(img, cfg)
    assert out.shape == img.shape and out.dtype == np.uint8
