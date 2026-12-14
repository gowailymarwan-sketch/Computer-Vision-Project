from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .classifiers import warmup_cosine
from .m2_data import BORDER, PET, SIZE, hwc_to_chw, make_loader, sync

INST_GRID = [{"lr": lr} for lr in (0.005, 0.02)]
INST_MAX_EPOCHS = 8
INST_BATCH = 8
MERGE_BORDER = True
IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)
SCORE_THRESHOLD = 0.5


def pet_mask(mask_cls: np.ndarray, merge_border: bool = MERGE_BORDER) -> np.ndarray:
    m = mask_cls == PET
    if merge_border:
        m = m | (mask_cls == BORDER)
    return m


def box_from_mask(m: np.ndarray) -> np.ndarray:
    """[x0, y0, x1, y1] in pixel-edge coordinates (x1, y1 exclusive)."""
    ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


def instance_target(mask_cls: np.ndarray, merge_border: bool = MERGE_BORDER) -> dict:
    """One instance per image: the pet pixels of the trimap (plus the border if merged) and their bounding box."""
    m = pet_mask(mask_cls, merge_border)
    if not m.any():
        h, w = m.shape
        return {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, h, w), dtype=torch.uint8)}
    return {"boxes": torch.from_numpy(box_from_mask(m))[None],
            "labels": torch.ones(1, dtype=torch.int64),
            "masks": torch.from_numpy(m.astype(np.uint8))[None]}


def build_maskrcnn(pretrained: bool = True, size: int = SIZE) -> nn.Module:
    """torchvision Mask R-CNN (ResNet-50-FPN), COCO-pretrained; new 2-class box and mask predictors."""
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    w = MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    model = maskrcnn_resnet50_fpn(weights=w, weights_backbone=None, min_size=size, max_size=size)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


class InstanceDataset(torch.utils.data.Dataset):
    def __init__(self, images, masks, train: bool):
        self.images, self.masks, self.train = images, masks, train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = np.asarray(self.images[i])
        m = np.asarray(self.masks[i])
        if self.train and torch.rand(1).item() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        x = hwc_to_chw(img).float().div_(255.0)
        return x, instance_target(np.ascontiguousarray(m))


def collate(batch):
    return tuple(zip(*batch))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def mask_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    fa = a.reshape(len(a), -1).astype(np.float32)
    fb = b.reshape(len(b), -1).astype(np.float32)
    inter = fa @ fb.T
    union = fa.sum(1)[:, None] + fb.sum(1)[None, :] - inter
    return inter / np.maximum(union, 1e-12)


class APAccumulator:
    """Collects per-image IoU matrices, then computes COCO-style AP (101-point interpolation)."""

    def __init__(self, max_dets: int = 100):
        self.max_dets = max_dets
        self.items = []
        self.n_gt = 0

    def add(self, scores: np.ndarray, ious: np.ndarray, n_gt: int):
        order = np.argsort(-scores, kind="mergesort")[: self.max_dets]
        self.items.append((scores[order], ious[order]))
        self.n_gt += n_gt

    def ap(self, thr: float) -> float:
        if self.n_gt == 0:
            return float("nan")
        all_scores, all_tp = [], []
        for scores, ious in self.items:
            matched = np.zeros(ious.shape[1], bool)
            tp = np.zeros(len(scores), bool)
            for d in range(len(scores)):
                best, g_best = min(thr, 1 - 1e-10), -1
                for g in range(ious.shape[1]):
                    if matched[g] or ious[d, g] < best:
                        continue
                    best, g_best = ious[d, g], g
                if g_best >= 0:
                    matched[g_best] = True
                    tp[d] = True
            all_scores.append(scores)
            all_tp.append(tp)
        if not all_scores or sum(len(s) for s in all_scores) == 0:
            return 0.0
        s = np.concatenate(all_scores)
        tp = np.concatenate(all_tp)[np.argsort(-s, kind="mergesort")]
        tpc, fpc = np.cumsum(tp), np.cumsum(~tp)
        rc = tpc / self.n_gt
        pr = tpc / np.maximum(tpc + fpc, np.finfo(float).eps)
        for i in range(len(pr) - 1, 0, -1):
            pr[i - 1] = max(pr[i - 1], pr[i])
        rec_thrs = np.linspace(0, 1, 101)
        idx = np.searchsorted(rc, rec_thrs, side="left")
        q = np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0)
        return float(q.mean())

    def summary(self) -> dict:
        aps = [self.ap(t) for t in IOU_THRESHOLDS]
        return {"AP50": aps[0], "AP75": aps[5], "AP": float(np.mean(aps))}


@torch.no_grad()
def evaluate_instances(model, images, masks, device, batch_size: int = 16, workers: int = 0) -> dict:
    """Box AP and mask AP (0.5 and 0.5:0.95), the predicted pet mask of every image (union of detections with
    score >= 0.5) and its IoU with the ground truth, and the inference seconds per image."""
    model.eval()
    amp = device.type == "cuda"
    loader = make_loader(InstanceDataset(images, masks, train=False), batch_size, False, workers, collate_fn=collate)
    acc_box, acc_mask = APAccumulator(), APAccumulator()
    union = np.zeros((len(images),) + tuple(images.shape[1:3]), np.uint8)
    pet_iou = np.zeros(len(images))
    k, t_model = 0, 0.0
    for xs, targets in loader:
        sync(device)
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            outs = model([x.to(device) for x in xs])
        sync(device)
        t_model += time.perf_counter() - t0
        for out, tgt in zip(outs, targets):
            scores = out["scores"].float().cpu().numpy()
            dboxes = out["boxes"].float().cpu().numpy()
            dmasks = (out["masks"][:, 0] >= 0.5).cpu().numpy()
            gboxes, gmasks = tgt["boxes"].numpy(), tgt["masks"].numpy().astype(bool)
            acc_box.add(scores, box_iou(dboxes, gboxes), len(gboxes))
            acc_mask.add(scores, mask_iou(dmasks, gmasks), len(gmasks))
            keep = scores >= SCORE_THRESHOLD
            u = dmasks[keep].any(0) if keep.any() else np.zeros(union.shape[1:], bool)
            union[k] = u
            g = gmasks.any(0) if len(gmasks) else np.zeros(union.shape[1:], bool)
            inter, uni = (u & g).sum(), (u | g).sum()
            pet_iou[k] = inter / uni if uni else 1.0
            k += 1
    b, m = acc_box.summary(), acc_mask.summary()
    return {"box_AP50": b["AP50"], "box_AP": b["AP"], "mask_AP50": m["AP50"], "mask_AP": m["AP"],
            "pet_mask": union, "pet_iou": pet_iou, "s_per_img": t_model / len(images)}


def train_maskrcnn(lr: float, train_imgs, train_masks, val_imgs, val_masks, device,
                   max_epochs: int = INST_MAX_EPOCHS, batch_size: int = INST_BATCH, seed: int = 42,
                   workers: int = 2, pretrained: bool = True, log=print):
    """Built-in multi-task loss (RPN + box + class + mask); SGD with warm-up + cosine; epochs chosen on VAL mask AP."""
    torch.manual_seed(seed)
    model = build_maskrcnn(pretrained).to(device)
    tr = make_loader(InstanceDataset(train_imgs, train_masks, True), batch_size, True, workers, seed, collate_fn=collate)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(max_epochs * len(tr), len(tr)))
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best, best_epoch, best_state = [], -1.0, 0, None
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        sums, n = {}, 0
        for xs, targets in tr:
            xs = [x.to(device) for x in xs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                losses = model(xs, targets)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(xs)
            sums["loss"] = sums.get("loss", 0.0) + loss.item() * len(xs)
            n += len(xs)
        ev = evaluate_instances(model, val_imgs, val_masks, device)
        row = {"epoch": epoch, **{k: v / n for k, v in sums.items()},
               **{f"val_{k}": ev[k] for k in ("box_AP50", "box_AP", "mask_AP50", "mask_AP")},
               "epoch_s": time.perf_counter() - t0}
        history.append(row)
        log(f"  epoch {epoch:2d}  loss {row['loss']:.4f} | val box AP {ev['box_AP']:.4f} mask AP {ev['mask_AP']:.4f}"
            f"  ({time.perf_counter() - t0:.0f} s)")
        if ev["mask_AP"] > best:
            best, best_epoch = ev["mask_AP"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    record = {"lr": lr, "history": history, "best_epoch": best_epoch, "val_mask_AP": best,
              "train_time_s": time.perf_counter() - t_start,
              "n_params": sum(p.numel() for p in model.parameters()),
              "n_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    return model, record
