"""U-Net EfficientNet-B0 localiser & disc/cup segmenter (Master Plan §5.1, D11).

Uses lazy imports for torch / segmentation_models_pytorch / safetensors so core CI
and contract tests run cleanly without multi-GB GPU wheels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.contracts.schemas import LocalizationResult
from glaucotrust.preprocessing.geometry import (
    DEFAULT_CROP_SCALE,
    LOCALIZER_SIZE,
    MIN_DISC_AREA_FRACTION,
    SEGMENTER_SIZE,
    compute_disc_bbox_and_crop,
    extract_square_crop,
    imagenet_normalize,
    invert_letterbox_array,
    letterbox_image,
)

MASK_THRESHOLD = 0.5
DICE_EPS = 1e-6


def _require_torch() -> Any:
    import torch

    return torch


def build_unet_effb0(
    *,
    classes: int,
    encoder_weights: str | None = "imagenet",
) -> Any:
    """Construct smp U-Net with EfficientNet-B0 encoder (classes=1 localiser, classes=2 segmenter)."""
    import segmentation_models_pytorch as smp

    if classes not in (1, 2):
        raise ValueError(f"Expected classes in (1, 2), got {classes}")
    return smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=classes,
        activation=None,
    )


def soft_dice_bce_loss(logits: Any, targets: Any, *, eps: float = DICE_EPS) -> Any:
    """Approved D11 loss: 0.5 * per-image soft Dice + 0.5 * BCE (eps=1e-6)."""
    torch = _require_torch()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    # Per-image, per-channel soft Dice averaged over batch and channels
    dims = (2, 3)
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    dice_loss = 1.0 - dice.mean()
    return 0.5 * dice_loss + 0.5 * bce


def save_safetensors(model: Any, path: Path) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(state, str(path))


def load_safetensors(model: Any, path: Path, *, device: str = "cpu") -> Any:
    from safetensors.torch import load_file

    state = load_file(str(path), device=device)
    model.load_state_dict(state, strict=True)
    return model


class UnetDiscLocalizer:
    """Master Plan §7 Localizer implementation backed by trained localizer.safetensors."""

    def __init__(
        self,
        model: Any,
        *,
        device: str = "cpu",
        input_size: int = LOCALIZER_SIZE,
        crop_size: int = SEGMENTER_SIZE,
        crop_scale: float = DEFAULT_CROP_SCALE,
        mask_threshold: float = MASK_THRESHOLD,
        min_disc_area_fraction: float = MIN_DISC_AREA_FRACTION,
    ) -> None:
        self.model = model
        self.device = device
        self.input_size = input_size
        self.crop_size = crop_size
        self.crop_scale = crop_scale
        self.mask_threshold = mask_threshold
        self.min_disc_area_fraction = min_disc_area_fraction
        self.model.eval()

    def predict_disc_prob(self, img: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
        torch = _require_torch()
        lb_img, lb_tf = letterbox_image(img, size=self.input_size)
        x = torch.from_numpy(imagenet_normalize(lb_img)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            prob_512 = torch.sigmoid(self.model(x))[0, 0].detach().cpu().numpy().astype(np.float32)
        prob_orig = invert_letterbox_array(prob_512, lb_tf, is_mask=False)
        return prob_orig, lb_tf

    def find_disc(
        self,
        img: Image.Image,
    ) -> tuple[LocalizationResult, Image.Image | None, dict[str, Any]]:
        prob_orig, lb_tf = self.predict_disc_prob(img)
        disc_bin = (prob_orig >= self.mask_threshold).astype(np.uint8)
        ok, disc_box, crop_box, area_frac = compute_disc_bbox_and_crop(
            disc_bin,
            crop_scale=self.crop_scale,
            min_disc_area_fraction=self.min_disc_area_fraction,
        )
        if not ok or disc_box is None or crop_box is None:
            loc = LocalizationResult(
                status="failed",
                disc_area_fraction=round(area_frac, 6),
                reason="disc_area_below_min_fraction",
            )
            return loc, None, {"letterbox": lb_tf}

        crop_img, crop_tf = extract_square_crop(img, crop_box, out_size=self.crop_size)
        loc = LocalizationResult(
            status="ok",
            disc_box_xyxy=disc_box,
            crop_box_xyxy=crop_box,
            disc_area_fraction=round(area_frac, 6),
        )
        return loc, crop_img, {"letterbox": lb_tf, "crop": crop_tf}
