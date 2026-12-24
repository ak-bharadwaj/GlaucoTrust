"""Fixed D21 localiser augmentation recipe for the single disclosed G1 retry.

Authoritative reference: docs/DECISIONS.md D21 (approved 2026-12-24).
Pure Pillow + NumPy (zero OpenCV/torch dependency) so unit tests run identically in CI.

Fixed recipe:
  1. Horizontal flip (p = 0.5)
  2. Rotation +/- 15 degrees
  3. Scale 0.7 - 1.3
  4. Translation +/- 10% of image width/height
     (Items 2-4 combined in a single affine transform; RGB BILINEAR + black fill,
      mask NEAREST + 0 fill so masks follow every geometric transform exactly.)
  5. Brightness +/- 0.3 (factor 0.7 - 1.3)
  6. Contrast +/- 0.3 (factor 0.7 - 1.3)
  7. Gamma 0.7 - 1.5 (applied in [0, 1] RGB)
  8. Mild hue/saturation (hue shift +/- 0.04, saturation factor 0.8 - 1.2)
  9. Mild Gaussian blur (p = 0.5, sigma 0.2 - 1.2 px)
     (Items 5-9 apply to RGB only; masks are untouched.)
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

D21_RECIPE_PARAMS: dict[str, Any] = {
    "name": "d21_g1_retry",
    "hflip_prob": 0.5,
    "rotation_deg": [-15.0, 15.0],
    "scale": [0.7, 1.3],
    "translation_frac": [-0.10, 0.10],
    "brightness_factor": [0.7, 1.3],
    "contrast_factor": [0.7, 1.3],
    "gamma": [0.7, 1.5],
    "hue_shift_frac": [-0.04, 0.04],
    "saturation_factor": [0.8, 1.2],
    "gaussian_blur_prob": 0.5,
    "gaussian_blur_sigma": [0.2, 1.2],
    "image_affine_resample": "BILINEAR",
    "mask_affine_resample": "NEAREST",
    "border_fill": 0,
}


def compute_inverse_affine_coeffs(
    width: int,
    height: int,
    *,
    angle_deg: float,
    scale: float,
    tx_px: float,
    ty_px: float,
) -> tuple[float, float, float, float, float, float]:
    """Return PIL Image.Transform.AFFINE 6-tuple mapping output (x', y') -> input (x, y).

    Forward transform: rotate around center by +angle_deg (standard CCW math coords),
    scale by `scale`, then translate by `(tx_px, ty_px)`.
    Note: in image coords (+y down), positive angle_deg rotates visually clockwise.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    cx = width / 2.0
    cy = height / 2.0
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    a = cos_a / scale
    b = sin_a / scale
    d = -sin_a / scale
    e = cos_a / scale

    ox = cx + tx_px
    oy = cy + ty_px
    c = cx - a * ox - b * oy
    f = cy - d * ox - e * oy
    return (a, b, c, d, e, f)


def apply_geometric_transform(
    img: Image.Image,
    mask: np.ndarray,
    *,
    hflip: bool,
    angle_deg: float,
    scale: float,
    tx_frac: float,
    ty_frac: float,
) -> tuple[Image.Image, np.ndarray]:
    """Apply identical horizontal flip + affine (rot, scale, translate) to RGB image and binary mask."""
    rgb = img.convert("RGB")
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={mask.shape}")
    w, h = rgb.size
    if mask.shape != (h, w):
        raise ValueError(f"Image size {(w, h)} does not match mask shape {mask.shape}")

    mask_bin = (mask > 0).astype(np.uint8) * 255
    mask_im = Image.fromarray(mask_bin, mode="L")

    if hflip:
        rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask_im = mask_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    coeffs = compute_inverse_affine_coeffs(
        w,
        h,
        angle_deg=angle_deg,
        scale=scale,
        tx_px=tx_frac * w,
        ty_px=ty_frac * h,
    )
    rgb_out = rgb.transform(
        (w, h),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=(0, 0, 0),
    )
    mask_out_im = mask_im.transform(
        (w, h),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.NEAREST,
        fillcolor=0,
    )
    mask_out = (np.asarray(mask_out_im, dtype=np.uint8) > 0).astype(np.uint8)
    return rgb_out, mask_out


def apply_photometric_transform(
    img: Image.Image,
    *,
    brightness_factor: float,
    contrast_factor: float,
    gamma: float,
    hue_shift_frac: float,
    saturation_factor: float,
    blur_sigma: float | None,
) -> Image.Image:
    """Apply photometric-only transforms (brightness, contrast, gamma, hue/sat, blur) to RGB image."""
    rgb = img.convert("RGB")
    rgb = ImageEnhance.Brightness(rgb).enhance(brightness_factor)
    rgb = ImageEnhance.Contrast(rgb).enhance(contrast_factor)

    # Gamma in [0, 1] RGB
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = np.clip(arr, 0.0, 1.0) ** float(gamma)
    rgb = Image.fromarray(np.round(arr * 255.0).astype(np.uint8), mode="RGB")

    # Mild hue/saturation in HSV space
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    h_shift = hue_shift_frac * 256.0
    hsv[:, :, 0] = (hsv[:, :, 0] + h_shift) % 256.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_factor, 0.0, 255.0)
    rgb = Image.fromarray(np.round(hsv).astype(np.uint8), mode="HSV").convert("RGB")

    if blur_sigma is not None and blur_sigma > 0:
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=float(blur_sigma)))
    return rgb


def apply_d21_augmentation(
    img: Image.Image,
    mask: np.ndarray,
    *,
    rng: random.Random | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Sample and apply the locked D21 augmentation recipe to (image, binary_mask)."""
    r = rng if rng is not None else random
    hflip = r.random() < D21_RECIPE_PARAMS["hflip_prob"]
    angle_deg = r.uniform(*D21_RECIPE_PARAMS["rotation_deg"])
    scale = r.uniform(*D21_RECIPE_PARAMS["scale"])
    tx_frac = r.uniform(*D21_RECIPE_PARAMS["translation_frac"])
    ty_frac = r.uniform(*D21_RECIPE_PARAMS["translation_frac"])

    brightness_factor = r.uniform(*D21_RECIPE_PARAMS["brightness_factor"])
    contrast_factor = r.uniform(*D21_RECIPE_PARAMS["contrast_factor"])
    gamma = r.uniform(*D21_RECIPE_PARAMS["gamma"])
    hue_shift_frac = r.uniform(*D21_RECIPE_PARAMS["hue_shift_frac"])
    saturation_factor = r.uniform(*D21_RECIPE_PARAMS["saturation_factor"])
    blur_sigma = (
        r.uniform(*D21_RECIPE_PARAMS["gaussian_blur_sigma"])
        if r.random() < D21_RECIPE_PARAMS["gaussian_blur_prob"]
        else None
    )

    rgb_geo, mask_geo = apply_geometric_transform(
        img,
        mask,
        hflip=hflip,
        angle_deg=angle_deg,
        scale=scale,
        tx_frac=tx_frac,
        ty_frac=ty_frac,
    )
    rgb_out = apply_photometric_transform(
        rgb_geo,
        brightness_factor=brightness_factor,
        contrast_factor=contrast_factor,
        gamma=gamma,
        hue_shift_frac=hue_shift_frac,
        saturation_factor=saturation_factor,
        blur_sigma=blur_sigma,
    )
    return rgb_out, mask_geo
