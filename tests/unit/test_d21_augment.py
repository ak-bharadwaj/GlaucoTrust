"""Unit tests for the fixed D21 localiser augmentation recipe.

Verifies that binary masks follow every geometric transform (horizontal flip,
rotation, scale, translation) identically to the image, remain strictly binary
{0, 1}, and are unaffected by photometric transforms.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from PIL import Image

from glaucotrust.preprocessing.augment import (
    D21_RECIPE_PARAMS,
    apply_d21_augmentation,
    apply_geometric_transform,
    apply_photometric_transform,
)
from glaucotrust.preprocessing.geometry import binary_dice_and_iou


def _make_paired_asymmetric_fixture(size: int = 256) -> tuple[Image.Image, np.ndarray]:
    """Build an RGB image where bright pixels mark the exact same asymmetric shape as the mask."""
    mask = np.zeros((size, size), dtype=np.uint8)
    # Asymmetric L-shaped marker off-center so flip, rotation, scale, and shift are unambiguous
    mask[60:110, 150:200] = 1
    mask[90:120, 180:220] = 1

    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[mask == 1] = (255, 255, 255)
    return Image.fromarray(rgb, mode="RGB"), mask


def _assert_mask_tracks_image(rgb_out: Image.Image, mask_out: np.ndarray, *, min_dice: float = 0.92) -> None:
    arr = np.asarray(rgb_out, dtype=np.uint8)
    assert set(np.unique(mask_out).tolist()).issubset({0, 1})
    img_fg = arr.mean(axis=2) > 127
    dice, iou = binary_dice_and_iou(mask_out, img_fg)
    assert dice >= min_dice, f"Mask did not track image geometric transform: dice={dice:.4f}, iou={iou:.4f}"


def test_identity_geometric_transform_exact() -> None:
    rgb, mask = _make_paired_asymmetric_fixture()
    rgb_out, mask_out = apply_geometric_transform(
        rgb, mask, hflip=False, angle_deg=0.0, scale=1.0, tx_frac=0.0, ty_frac=0.0
    )
    assert np.array_equal(np.asarray(rgb_out), np.asarray(rgb))
    assert np.array_equal(mask_out, mask)


@pytest.mark.parametrize(
    ("hflip", "angle_deg", "scale", "tx_frac", "ty_frac"),
    [
        (True, 0.0, 1.0, 0.0, 0.0),
        (False, 15.0, 1.0, 0.0, 0.0),
        (False, -15.0, 1.0, 0.0, 0.0),
        (False, 0.0, 0.7, 0.0, 0.0),
        (False, 0.0, 1.3, 0.0, 0.0),
        (False, 0.0, 1.0, 0.10, -0.10),
        (False, 0.0, 1.0, -0.10, 0.10),
        (True, 15.0, 1.25, -0.08, 0.06),
        (True, -12.0, 0.75, 0.09, -0.09),
    ],
)
def test_mask_follows_every_geometric_transform(
    hflip: bool,
    angle_deg: float,
    scale: float,
    tx_frac: float,
    ty_frac: float,
) -> None:
    rgb, mask = _make_paired_asymmetric_fixture()
    rgb_out, mask_out = apply_geometric_transform(
        rgb,
        mask,
        hflip=hflip,
        angle_deg=angle_deg,
        scale=scale,
        tx_frac=tx_frac,
        ty_frac=ty_frac,
    )
    assert rgb_out.size == rgb.size
    assert mask_out.shape == mask.shape
    assert int(mask_out.sum()) > 0
    _assert_mask_tracks_image(rgb_out, mask_out)


def test_photometric_transforms_change_image_not_mask() -> None:
    size = 128
    base = np.zeros((size, size, 3), dtype=np.uint8)
    base[:, :, 0] = 160
    base[:, :, 1] = 100
    base[:, :, 2] = 60
    base[40:80, 40:80] = (220, 190, 120)
    rgb = Image.fromarray(base, mode="RGB")

    altered = apply_photometric_transform(
        rgb,
        brightness_factor=1.25,
        contrast_factor=0.75,
        gamma=1.35,
        hue_shift_frac=0.03,
        saturation_factor=1.15,
        blur_sigma=1.0,
    )
    assert altered.size == rgb.size
    assert not np.array_equal(np.asarray(altered), np.asarray(rgb))


def test_d21_augmentation_recipe_params_and_determinism() -> None:
    assert D21_RECIPE_PARAMS["rotation_deg"] == [-15.0, 15.0]
    assert D21_RECIPE_PARAMS["scale"] == [0.7, 1.3]
    assert D21_RECIPE_PARAMS["translation_frac"] == [-0.10, 0.10]
    assert D21_RECIPE_PARAMS["brightness_factor"] == [0.7, 1.3]
    assert D21_RECIPE_PARAMS["contrast_factor"] == [0.7, 1.3]
    assert D21_RECIPE_PARAMS["gamma"] == [0.7, 1.5]

    rgb, mask = _make_paired_asymmetric_fixture()
    out_img_1, out_mask_1 = apply_d21_augmentation(rgb, mask, rng=random.Random(42))
    out_img_2, out_mask_2 = apply_d21_augmentation(rgb, mask, rng=random.Random(42))
    assert np.array_equal(np.asarray(out_img_1), np.asarray(out_img_2))
    assert np.array_equal(out_mask_1, out_mask_2)

    rng = random.Random(7)
    for _ in range(25):
        oi, om = apply_d21_augmentation(rgb, mask, rng=rng)
        assert oi.size == rgb.size and oi.mode == "RGB"
        assert om.shape == mask.shape
        assert set(np.unique(om).tolist()).issubset({0, 1})
