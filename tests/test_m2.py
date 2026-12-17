import numpy as np
import pytest
import torch

from src import classifiers as CL
from src import instance as INS
from src import m2_data as M
from src import segmentation as SEG


def test_trimap_mapping_and_nearest_resize():
    t = np.array([[1, 2], [3, 2]], np.uint8)
    c = M.trimap_to_classes(t)
    assert c.tolist() == [[M.PET, M.BACKGROUND], [M.BORDER, M.BACKGROUND]]
    big = M.resize_mask(np.kron(c, np.ones((50, 50), np.uint8)), 64)
    assert set(np.unique(big)) <= {0, 1, 2}          # nearest neighbour never invents new labels


def test_instance_target_box_and_border_merge():
    m = np.zeros((10, 12), np.uint8)
    m[2:5, 3:7] = M.PET
    m[5, 3:7] = M.BORDER
    t = INS.instance_target(m, merge_border=True)
    assert t["boxes"].tolist() == [[3, 2, 7, 6]]       # x0, y0, x1, y1 (exclusive end)
    assert t["masks"].sum() == 4 * 4 and t["labels"].tolist() == [1]
    t2 = INS.instance_target(m, merge_border=False)
    assert t2["boxes"].tolist() == [[3, 2, 7, 5]]
    empty = INS.instance_target(np.zeros((8, 8), np.uint8))
    assert empty["boxes"].shape == (0, 4) and empty["masks"].shape == (0, 8, 8)


def test_box_and_mask_iou():
    a = np.array([[0, 0, 2, 2]], float)
    b = np.array([[1, 0, 3, 2], [0, 0, 2, 2]], float)
    np.testing.assert_allclose(INS.box_iou(a, b), [[2 / 6, 1.0]])
    ma = np.zeros((1, 4, 4), bool)
    ma[0, :2, :2] = True
    mb = np.zeros((1, 4, 4), bool)
    mb[0, :2, 1:3] = True
    np.testing.assert_allclose(INS.mask_iou(ma, mb), [[2 / 6]])


def _ap(items, n_gt=None):
    acc = INS.APAccumulator()
    for scores, ious in items:
        acc.add(np.array(scores, float), np.array(ious, float).reshape(len(scores), -1), np.array(ious).shape[-1])
    return acc


def test_ap_perfect_and_false_positive():
    perfect = _ap([([0.9], [[1.0]]), ([0.8], [[1.0]])])
    assert perfect.ap(0.5) == pytest.approx(1.0)
    with_fp = _ap([([0.95, 0.9], [[0.0], [1.0]]), ([0.8], [[1.0]])])
    assert with_fp.ap(0.5) == pytest.approx(2 / 3)       # precision envelope is 2/3 at every recall


def test_ap_missed_object_and_threshold():
    acc = INS.APAccumulator()
    acc.add(np.array([0.9]), np.array([[1.0, 0.0]]), 2)
    assert acc.ap(0.5) == pytest.approx(51 / 101)           # recall reaches 0.5 only
    loose = _ap([([0.9], [[0.6]])])
    assert loose.ap(0.5) == pytest.approx(1.0) and loose.ap(0.75) == pytest.approx(0.0)


def test_seg_metrics():
    gt = np.array([[0, 0, 1, 1], [2, 2, 1, 1]])
    pred = np.array([[0, 1, 1, 1], [2, 0, 1, 1]])
    cm = SEG.confusion(pred, gt)
    assert cm.sum() == 8 and np.trace(cm) == 6
    m = SEG.seg_metrics(cm)
    assert m["pixel_acc"] == pytest.approx(6 / 8)
    assert m["IoU_pet"] == pytest.approx(4 / 5) and m["IoU_background"] == pytest.approx(1 / 3)
    assert m["IoU_border"] == pytest.approx(1 / 2)
    assert m["mIoU"] == pytest.approx((4 / 5 + 1 / 3 + 1 / 2) / 3)


def test_freezing_and_head():
    model = CL.build_model("resnet50", dropout=0.2, freeze=2, pretrained=False)
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert frozen and all(n.startswith(("conv1", "bn1", "layer1", "layer2")) for n in frozen)
    assert all(p.requires_grad for n, p in model.named_parameters() if n.startswith(("layer3", "layer4", "fc")))
    CL.set_train_mode(model, CL.frozen_prefixes("resnet50", 2))
    assert not model.layer1[0].bn1.training and model.layer3[0].bn1.training
    with torch.no_grad():
        assert model.eval()(torch.zeros(2, 3, 64, 64)).shape == (2, 37)
    total, trainable = CL.count_parameters(model)
    assert 0 < trainable < total


@pytest.mark.parametrize("arch", list(CL.ARCHS))
def test_every_arch_prefixes_exist(arch):
    model = CL.build_model(arch, freeze=1, pretrained=False)
    names = [n for n, _ in model.named_parameters()]
    for p in CL.frozen_prefixes(arch, 4):
        assert any(n.startswith(p + ".") or n == p for n in names), p


def test_search_space_and_schedule():
    rng = np.random.default_rng(0)
    cfgs = [CL.sample_config(rng) for _ in range(50)]
    assert all(1e-5 <= c["lr"] <= 1e-3 and 0 <= c["dropout"] <= 0.5 for c in cfgs)
    assert {c["aug"] for c in cfgs} == {"weak", "medium", "strong"}
    assert CL.sample_config(np.random.default_rng(3)) == CL.sample_config(np.random.default_rng(3))
    f = CL.warmup_cosine(100, 10)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0) and f(100) == pytest.approx(0.0, abs=1e-9)
    assert len(CL.GRID) <= 8


def test_augmentation_shapes():
    img = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    for s in M.AUG:
        x = M.train_transform(s)(M.hwc_to_chw(img))
        assert x.shape == (3, 224, 224) and x.dtype == torch.uint8
    assert M.eval_transform()(M.hwc_to_chw(img)).shape == (3, 224, 224)
    x = M.to_input(M.hwc_to_chw(img)[None], "cpu")
    assert x.dtype == torch.float32 and abs(float(x.mean())) < 3


def test_mcnemar_counts_and_exact_p_value():
    from src.m2_figures import mcnemar

    a = np.array([1, 1, 1, 1, 1, 0, 1], bool)
    b = np.array([0, 0, 0, 0, 0, 0, 1], bool)
    assert mcnemar(a, b) == (5, 0, 2 / 2 ** 5)
    assert mcnemar(a, a) == (0, 0, 1.0)
