from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import knn
from .m2_data import ImageLabelDataset, eval_transform, make_loader, sync, to_input, train_transform

NUM_CLASSES = 37

ARCHS = {
    "resnet50": {"timm": "resnet50.a1_in1k", "kind": "convolutional network",
                 "stem": ["conv1", "bn1"], "stages": ["layer1", "layer2", "layer3", "layer4"]},
    "swin_t": {"timm": "swin_tiny_patch4_window7_224.ms_in1k", "kind": "transformer",
               "stem": ["patch_embed"], "stages": ["layers.0", "layers.1", "layers.2", "layers.3"]},
    "convnext_t": {"timm": "convnext_tiny.fb_in1k", "kind": "modernised convolutional network (our choice)",
                   "stem": ["stem"], "stages": ["stages.0", "stages.1", "stages.2", "stages.3"]},
}

DEFAULTS = {"lr": 1e-4, "weight_decay": 0.05, "batch_size": 64, "dropout": 0.2, "label_smoothing": 0.1,
            "aug": "medium", "freeze": 0, "seed": 42}
MAX_EPOCHS = 12
PATIENCE = 3

GRID = [{"lr": lr, "freeze": fz} for fz in (0, 2) for lr in (3e-5, 1e-4, 3e-4, 1e-3)]

SEARCH_SPACE = {
    "lr": ("log", 1e-5, 1e-3),
    "weight_decay": ("log", 1e-3, 0.3),
    "batch_size": ("choice", [32, 48, 64, 96]),
    "dropout": ("uniform", 0.0, 0.5),
    "label_smoothing": ("uniform", 0.0, 0.2),
    "aug": ("choice", ["weak", "medium", "strong"]),
    "freeze": ("choice", [0, 1, 2]),
}


def frozen_prefixes(arch: str, n_frozen: int) -> list[str]:
    """Freezing n stages also freezes the stem in front of them."""
    if n_frozen <= 0:
        return []
    a = ARCHS[arch]
    return a["stem"] + a["stages"][:n_frozen]


def _in(name: str, prefixes) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def build_model(arch: str, dropout: float = 0.0, freeze: int = 0, pretrained: bool = True,
                num_classes: int = NUM_CLASSES) -> nn.Module:
    import timm

    model = timm.create_model(ARCHS[arch]["timm"], pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
    prefixes = frozen_prefixes(arch, freeze)
    for name, p in model.named_parameters():
        if _in(name, prefixes):
            p.requires_grad_(False)
    return model


def set_train_mode(model: nn.Module, prefixes) -> None:
    """Train mode, but frozen BatchNorm layers keep their ImageNet running statistics."""
    model.train()
    for name, mod in model.named_modules():
        if _in(name, prefixes) and isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_size_mb(model: nn.Module) -> float:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 1e6


def warmup_cosine(total_steps: int, warmup_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return f


@torch.no_grad()
def predict_logits(model, loader, device):
    """Logits, labels and inference seconds per image."""
    model.eval()
    amp = device.type == "cuda"
    outs, ys = [], []
    sync(device)
    t0 = time.perf_counter()
    for xb, yb in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            outs.append(model(to_input(xb, device)).float().cpu())
        ys.append(yb)
    sync(device)
    n = sum(len(y) for y in ys)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy(), (time.perf_counter() - t0) / n


def train_classifier(cfg: dict, train_imgs, train_y, val_imgs, val_y, device, max_epochs: int = MAX_EPOCHS,
                     patience: int = PATIENCE, workers: int = 2, pretrained: bool = True, log=print):
    """Same recipe for every network: AdamW, 1 warm-up epoch then cosine decay, cross-entropy with label
    smoothing, early stopping on VAL accuracy. Returns the model with its best VAL weights and a record."""
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = build_model(cfg["arch"], cfg["dropout"], cfg["freeze"], pretrained).to(device)
    prefixes = frozen_prefixes(cfg["arch"], cfg["freeze"])
    tr = make_loader(ImageLabelDataset(train_imgs, train_y, train_transform(cfg["aug"])), cfg["batch_size"], True,
                     workers, cfg["seed"])
    va = make_loader(ImageLabelDataset(val_imgs, val_y, eval_transform()), 128, False, workers)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(max_epochs * len(tr), len(tr)))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    history, best_acc, best_epoch, best_state, bad = [], -1.0, 0, None, 0
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        set_train_mode(model, prefixes)
        loss_sum, correct, n = 0.0, 0, 0
        for xb, yb in tr:
            x, y = to_input(xb, device), yb.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
                loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        logits, yv, _ = predict_logits(model, va, device)
        val_loss = float(nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(yv).long()))
        val_acc = knn.accuracy(yv, logits.argmax(1))
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "train_acc": correct / n,
                        "val_loss": val_loss, "val_acc": val_acc, "epoch_s": time.perf_counter() - t0})
        log(f"  epoch {epoch:2d}  train loss {loss_sum / n:.3f} acc {correct / n:.3f} | "
            f"val loss {val_loss:.3f} acc {val_acc:.4f}  ({time.perf_counter() - t0:.0f} s)")
        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    train_time = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    total, trainable = count_parameters(model)
    record = {"config": cfg, "history": history, "best_epoch": best_epoch, "epochs_run": len(history),
              "val_acc": best_acc, "train_time_s": train_time, "n_params": total, "n_trainable": trainable,
              "size_mb": model_size_mb(model)}
    return model, record


def sample_config(rng: np.random.Generator, space: dict = SEARCH_SPACE) -> dict:
    cfg = {}
    for k, spec in space.items():
        kind = spec[0]
        if kind == "log":
            cfg[k] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif kind == "uniform":
            cfg[k] = float(rng.uniform(spec[1], spec[2]))
        else:
            v = spec[1][int(rng.integers(len(spec[1])))]
            cfg[k] = v.item() if hasattr(v, "item") else v
    return cfg


def evaluate(model, images, labels, device, workers: int = 2, batch_size: int = 128) -> dict:
    loader = make_loader(ImageLabelDataset(images, labels, eval_transform()), batch_size, False, workers)
    logits, y, s_per_img = predict_logits(model, loader, device)
    pred = logits.argmax(1)
    return {"acc": knn.accuracy(y, pred), "macro_f1": knn.macro_f1(y, pred, NUM_CLASSES),
            "pred": pred, "y": y, "s_per_img": s_per_img,
            "confusion": knn.confusion_matrix(y, pred, NUM_CLASSES)}


@torch.no_grad()
def time_inference(model, images, device, n: int = 64, batch_size: int = 1) -> float:
    """Seconds per image for n images at the given batch size (after one warm-up batch)."""
    model.eval().to(device)
    x = to_input(torch.from_numpy(np.ascontiguousarray(images[:batch_size])).permute(0, 3, 1, 2), device)
    x = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
    model(x)
    sync(device)
    t0 = time.perf_counter()
    reps = max(1, n // batch_size)
    for _ in range(reps):
        model(x)
    sync(device)
    return (time.perf_counter() - t0) / (reps * batch_size)
