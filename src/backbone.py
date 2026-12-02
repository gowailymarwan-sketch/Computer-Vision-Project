"""Method 2: frozen ImageNet-pretrained Vision Transformer as a feature extractor (no training).

Network : Swin-Tiny (patch 4, window 7, 224x224), timm model ``swin_tiny_patch4_window7_224``
Weights : ``ms_in1k`` (official Microsoft ImageNet-1k weights, top-1 81.2 %), via timm / HF Hub.
Output  : the classification head is removed (``num_classes=0``); the 7x7x768 final stage map
          goes through the model's LayerNorm and global average pooling -> one 768-d vector.
Input   : the 224x224 square resize of each image (``cache/{split}_224.npy``), scaled to [0,1]
          and normalised with the ImageNet mean/std.
"""
from __future__ import annotations

import time

import numpy as np
import torch

MODEL_NAME = "swin_tiny_patch4_window7_224.ms_in1k"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_model():
    import timm

    torch.manual_seed(0)
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    x = (batch_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


@torch.inference_mode()
def extract(model, images224: np.ndarray, batch_size: int = 32, progress: bool = True) -> tuple[np.ndarray, float]:
    """Returns (features (N, 768) float32, seconds per image for the forward pass)."""
    feats = []
    t0 = time.perf_counter()
    it = range(0, len(images224), batch_size)
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="backbone")
    for s in it:
        feats.append(model(to_tensor(np.asarray(images224[s:s + batch_size]))).numpy())
    dt = (time.perf_counter() - t0) / len(images224)
    return np.concatenate(feats).astype(np.float32), dt


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())
