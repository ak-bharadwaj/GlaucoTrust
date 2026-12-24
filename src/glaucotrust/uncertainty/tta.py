"""WP6 Test-Time Augmentation (K=16) for disc/cup segmentation (Master Plan §5.2, D12).

Exact 16 combinations:
  horizontal_flip in (False, True) x rotation_deg in (-10, -5, 5, 10) x gamma in (0.9, 1.1)

D12 conventions:
- Gamma applied in [0, 1] RGB prior to ImageNet normalization.
- Constant black (0) rotation border fill.
- Continuous probability maps inverse-warped via BILINEAR interpolation back to original
  crop / full-image coordinates BEFORE thresholding at 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.models.segmentation import MASK_THRESHOLD
from glaucotrust.preprocessing.geometry import imagenet_normalize, invert_crop_array

TTA_HFLIPS: tuple[bool, ...] = (False, True)
TTA_ROTATIONS_DEG: tuple[float, ...] = (-10.0, -5.0, 5.0, 10.0)
TTA_GAMMAS: tuple[float, ...] = (0.9, 1.1)


@dataclass(frozen=True)
class TTAConfig:
    hflip: bool
    rotation_deg: float
    gamma: float


def build_tta_schedule() -> list[TTAConfig]:
    """Return the exact deterministic K=16 TTA schedule specified in Master Plan §5.2."""
    return [
        TTAConfig(hflip=hf, rotation_deg=ang, gamma=gam)
        for hf in TTA_HFLIPS
        for ang in TTA_ROTATIONS_DEG
        for gam in TTA_GAMMAS
    ]


def apply_tta_forward(crop_rgb: Image.Image, cfg: TTAConfig) -> Image.Image:
    """Apply flip -> rotation (black fill) -> gamma in [0, 1] RGB (D12)."""
    im = crop_rgb.convert("RGB")
    if cfg.hflip:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if cfg.rotation_deg != 0.0:
        im = im.rotate(
            cfg.rotation_deg,
            resample=Image.Resampling.BILINEAR,
            fillcolor=(0, 0, 0),
        )
    if cfg.gamma != 1.0:
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.power(np.clip(arr, 0.0, 1.0), cfg.gamma)
        im = Image.fromarray(np.round(arr * 255.0).astype(np.uint8), mode="RGB")
    return im


def invert_tta_prob_map(prob_2d: np.ndarray, cfg: TTAConfig) -> np.ndarray:
    """Invert rotation (BILINEAR, fill=0) then horizontal flip on a continuous prob map (D12)."""
    arr = np.asarray(prob_2d, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape={arr.shape}")
    if cfg.rotation_deg != 0.0:
        arr = np.asarray(
            Image.fromarray(arr, mode="F").rotate(
                -cfg.rotation_deg,
                resample=Image.Resampling.BILINEAR,
                fillcolor=0.0,
            ),
            dtype=np.float32,
        )
    if cfg.hflip:
        arr = np.fliplr(arr).copy()
    return np.clip(arr, 0.0, 1.0)


class UnetTtaSegmenter:
    """Real K=16 TTA disc/cup segmenter returning original-coordinate binary mask pairs (§7)."""

    def __init__(
        self,
        model: Any,
        *,
        device: str = "cpu",
        mask_threshold: float = MASK_THRESHOLD,
    ) -> None:
        self.model = model
        self.device = device
        self.mask_threshold = mask_threshold
        self.schedule = build_tta_schedule()
        self.model.eval()

    def predict_probs_tta(
        self,
        crop_512: Image.Image,
        *,
        crop_transform: dict[str, Any] | None = None,
        k: int = 16,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Run K TTA forward passes and return continuous inverted (disc_prob, cup_prob) pairs."""
        import torch

        if k != 16:
            raise ValueError(f"Master Plan §5.2 requires k=16 TTA samples, got k={k}")
        batch_np = np.stack(
            [imagenet_normalize(apply_tta_forward(crop_512, cfg)) for cfg in self.schedule],
            axis=0,
        )
        x = torch.from_numpy(batch_np).to(self.device)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x)).detach().cpu().numpy().astype(np.float32)

        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for idx, cfg in enumerate(self.schedule):
            d_prob = invert_tta_prob_map(probs[idx, 0], cfg)
            c_prob = invert_tta_prob_map(probs[idx, 1], cfg)
            if crop_transform is not None:
                d_prob = invert_crop_array(d_prob, crop_transform, is_mask=False)
                c_prob = invert_crop_array(c_prob, crop_transform, is_mask=False)
            pairs.append((d_prob, c_prob))
        return pairs

    def samples(
        self,
        crop: Image.Image,
        k: int = 16,
        *,
        crop_transform: dict[str, Any] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return K=16 binary (disc_mask, cup_mask) pairs inverted to original coordinates."""
        prob_pairs = self.predict_probs_tta(crop, crop_transform=crop_transform, k=k)
        return [
            (
                (dp >= self.mask_threshold).astype(np.uint8),
                (cp >= self.mask_threshold).astype(np.uint8),
            )
            for dp, cp in prob_pairs
        ]
