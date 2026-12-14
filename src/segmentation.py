from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .classifiers import warmup_cosine
from .m2_data import SEG_CLASSES, hwc_to_chw, make_loader, sync, to_input

NUM_SEG = len(SEG_CLASSES)
SEG_GRID = [{"lr": lr} for lr in (1e-4, 3e-4, 1e-3)]
SEG_MAX_EPOCHS = 12
SEG_BATCH = 16


def build_deeplab(pretrained: bool = True) -> nn.Module:
    """DeepLabV3-ResNet50, COCO-pretrained (VOC labels); the last 1x1 classifier conv is replaced by a new
    3-class layer and the auxiliary head is removed. Everything is fine-tuned."""
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    w = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
    model = deeplabv3_resnet50(weights=w, weights_backbone=None)
    model.classifier[4] = nn.Conv2d(256, NUM_SEG, kernel_size=1)
    model.aux_classifier = None
    return model


class SegDataset(torch.utils.data.Dataset):
    def __init__(self, images, masks, train: bool, seed: int = 0):
        self.images, self.masks, self.train = images, masks, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = hwc_to_chw(self.images[i])
        m = torch.from_numpy(np.ascontiguousarray(self.masks[i])).long()
        if self.train and torch.rand(1).item() < 0.5:
            x, m = x.flip(-1), m.flip(-1)
        return x, m


def confusion(pred: np.ndarray, gt: np.ndarray, n: int = NUM_SEG) -> np.ndarray:
    """(n, n) pixel counts, rows = true class, columns = predicted class."""
    return np.bincount(gt.astype(np.int64).ravel() * n + pred.astype(np.int64).ravel(), minlength=n * n).reshape(n, n)


def seg_metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    out = {"mIoU": float(iou.mean()), "pixel_acc": float(tp.sum() / cm.sum())}
    out.update({f"IoU_{c}": float(v) for c, v in zip(SEG_CLASSES, iou)})
    return out


@torch.no_grad()
def predict_masks(model, images, device, batch_size: int = 32, workers: int = 0):
    """Predicted class map for every image (uint8) and inference seconds per image."""
    model.eval()
    amp = device.type == "cuda"
    loader = make_loader(ImageOnlyDataset(images), batch_size, False, workers)
    out = np.empty((len(images),) + tuple(images.shape[1:3]), np.uint8)
    k = 0
    sync(device)
    t0 = time.perf_counter()
    for xb in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(to_input(xb, device))["out"]
        out[k:k + len(xb)] = logits.argmax(1).to(torch.uint8).cpu().numpy()
        k += len(xb)
    sync(device)
    return out, (time.perf_counter() - t0) / len(images)


class ImageOnlyDataset(torch.utils.data.Dataset):
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return hwc_to_chw(self.images[i])


def evaluate_seg(model, images, masks, device, batch_size: int = 32) -> dict:
    pred, s = predict_masks(model, images, device, batch_size)
    cm = confusion(pred, np.asarray(masks))
    return {**seg_metrics(cm), "s_per_img": s, "confusion": cm, "pred": pred}


def train_segmentation(lr: float, train_imgs, train_masks, val_imgs, val_masks, device,
                       max_epochs: int = SEG_MAX_EPOCHS, batch_size: int = SEG_BATCH, weight_decay: float = 1e-4,
                       seed: int = 42, workers: int = 2, pretrained: bool = True, log=print):
    """Pixel-wise cross-entropy, AdamW with warm-up + cosine; the epoch count is chosen on VAL mIoU."""
    torch.manual_seed(seed)
    model = build_deeplab(pretrained).to(device)
    tr = make_loader(SegDataset(train_imgs, train_masks, True, seed), batch_size, True, workers, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(max_epochs * len(tr), len(tr)))
    loss_fn = nn.CrossEntropyLoss()
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history, best, best_epoch, best_state = [], -1.0, 0, None
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum, n = 0.0, 0
        for xb, mb in tr:
            x, m = to_input(xb, device), mb.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(x)["out"], m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(x)
            n += len(x)
        ev = evaluate_seg(model, val_imgs, val_masks, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "val_mIoU": ev["mIoU"],
                        "val_pixel_acc": ev["pixel_acc"], "epoch_s": time.perf_counter() - t0})
        log(f"  epoch {epoch:2d}  train loss {loss_sum / n:.4f} | val mIoU {ev['mIoU']:.4f} "
            f"pixel acc {ev['pixel_acc']:.4f}  ({time.perf_counter() - t0:.0f} s)")
        if ev["mIoU"] > best:
            best, best_epoch = ev["mIoU"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    record = {"lr": lr, "history": history, "best_epoch": best_epoch, "val_mIoU": best,
              "train_time_s": time.perf_counter() - t_start,
              "n_params": sum(p.numel() for p in model.parameters())}
    return model, record
