"""WP4 timm EfficientNet-B0 visual classifier helpers (Master Plan §5.1, D10).

Lazy-imports torch and timm so core CI stays free of multi-GB ML wheels.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def compute_balanced_class_weights(labels: Sequence[int], *, num_classes: int = 3) -> list[float]:
    """Approved D10 formula: N / (3 * n_c) computed strictly on training fold."""
    arr = np.asarray(list(labels), dtype=np.int64)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute class weights on empty training labels.")
    weights: list[float] = []
    for c in range(num_classes):
        n_c = int((arr == c).sum())
        if n_c == 0:
            raise ValueError(f"Training fold missing class {c}")
        weights.append(n / float(num_classes * n_c))
    return weights


def build_effb0_classifier(*, num_classes: int = 3, pretrained: bool = True) -> Any:
    import timm

    return timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=num_classes)


def set_head_only_trainable(model: Any, *, head_only: bool) -> None:
    """Freeze backbone during head-only warmup (5 epochs, lr=1e-3), or unfreeze all layers."""
    if not head_only:
        for param in model.parameters():
            param.requires_grad = True
        return
    for param in model.parameters():
        param.requires_grad = False
    classifier = model.get_classifier()
    for param in classifier.parameters():
        param.requires_grad = True


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
