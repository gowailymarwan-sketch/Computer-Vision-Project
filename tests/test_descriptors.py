import numpy as np
import pytest

from src import descriptors as D

rng = np.random.default_rng(0)


@pytest.fixture
def img():
    return rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)


def test_dimensions_match_names(img):
    feats = D.handcrafted_features(img)
    dims = D.handcrafted_dims()
    for f in D.FAMILIES:
        assert feats[f].shape == (dims[f],), f
        assert feats[f].dtype == np.float32
        assert np.all(np.isfinite(feats[f]))
    assert dims == {"colour": 90, "lbp": 188, "glcm": 60, "hog": 1764, "phog": 45}


def test_separate_functions_equal_combined(img):
    feats = D.handcrafted_features(img)
    np.testing.assert_allclose(D.colour_features(img), feats["colour"])
    np.testing.assert_allclose(D.lbp_features(img), feats["lbp"])
    np.testing.assert_allclose(D.glcm_features(img), feats["glcm"])
    np.testing.assert_allclose(D.hog_features(img), feats["hog"])
    np.testing.assert_allclose(D.pooled_hog_features(img), feats["phog"], rtol=1e-6)


def test_colour_moments_and_histograms():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:5, :, 0] = 255                     # half red pixels
    f = D.colour_features(img)
    assert f[0] == pytest.approx(0.5)       # mean R
    assert f[1] == pytest.approx(0.5)       # std R
    assert f[2] == pytest.approx(0.0, abs=1e-6)   # symmetric -> skew 0
    assert f[3] == pytest.approx(-2.0)      # two-point distribution: excess kurtosis -2
    hist_r = f[24:24 + D.RGB_BINS]
    assert hist_r.sum() == pytest.approx(1.0)
    assert hist_r[0] == pytest.approx(0.5) and hist_r[-1] == pytest.approx(0.5)
    hue = f[-D.HUE_BINS:]
    assert hue.sum() == pytest.approx(1.0)


def test_lbp_constant_image_is_all_ones_pattern():
    g = np.full((20, 20), 100, np.uint8)
    codes = D.lbp_codes(g, 8, 1.0)
    assert np.all(codes == 8)               # every neighbour >= centre -> 8 ones, uniform


def test_lbp_codes_range_and_hist(img):
    g = D.to_gray(img)
    for P, R in [(8, 1.0), (16, 2.0)]:
        c = D.lbp_codes(g, P, R)
        assert c.min() >= 0 and c.max() <= P + 1
        assert D.lbp_histogram(c, P).sum() == pytest.approx(1.0)


def test_lbp_rotation_invariance():
    g = rng.integers(0, 256, (40, 40), dtype=np.uint8)
    h1 = D.lbp_histogram(D.lbp_codes(g, 8, 1.0)[2:-2, 2:-2], 8)
    h2 = D.lbp_histogram(D.lbp_codes(np.rot90(g).copy(), 8, 1.0)[2:-2, 2:-2], 8)
    np.testing.assert_allclose(h1, h2, atol=1e-9)


def test_glcm_constant_image():
    q = np.full((16, 16), 3, np.int64)
    p = D.glcm(q, 0, 1)
    assert p.sum() == pytest.approx(1.0) and p[3, 3] == pytest.approx(1.0)
    contrast, homog, energy, corr, ent = D.glcm_stats(p)
    assert contrast == 0 and homog == 1 and energy == 1 and ent == 0


def test_glcm_symmetric_and_checkerboard():
    q = (np.indices((8, 8)).sum(0) % 2).astype(np.int64)   # checkerboard 0/1
    p = D.glcm(q, 0, 1, levels=2)
    np.testing.assert_allclose(p, p.T)
    assert p[0, 1] == pytest.approx(0.5)
    contrast, *_ = D.glcm_stats(p)
    assert contrast == pytest.approx(1.0)


def test_hog_vertical_edge_votes_orientation_zero():
    g = np.zeros((64, 64), np.uint8)
    g[:, 32:] = 255                          # vertical edge -> horizontal gradient (0 deg)
    h = D.cell_histograms(g, 8, 9)
    total = h.sum((0, 1))
    # angle 0 lies between bin 0 centre (10 deg) and bin 8 centre (170 deg): split equally
    assert total[0] == pytest.approx(total[8]) and total[0] > 0
    assert total[1:8].sum() == pytest.approx(0.0)


def test_hog_block_norm_unit_length(img):
    blocks = D.block_normalise(D.cell_histograms(D.to_gray(img)))
    norms = np.linalg.norm(blocks.reshape(blocks.shape[0], blocks.shape[1], -1), axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-3)
    assert blocks.max() <= 0.2 + 0.1        # clipped at 0.2 before renormalisation


def test_hog_dims_independent_of_resolution():
    for s in (64, 96, 128):
        x = rng.integers(0, 256, (s, s, 3), dtype=np.uint8)
        assert D.hog_features(x).shape == (1764,)
        assert D.pooled_hog_features(x).shape == (45,)
