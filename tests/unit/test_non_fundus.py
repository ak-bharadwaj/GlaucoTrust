"""Unit tests for obvious non-fundus image rejection."""

from __future__ import annotations

import numpy as np
from PIL import Image

from glaucotrust.quality.fundus_check import check_is_fundus_like


def test_accepts_synthetic_warm_fundus_like_image() -> None:
    arr = np.zeros((512, 512, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:512, :512]
    mask = ((yy - 256) ** 2 + (xx - 256) ** 2) <= 210**2
    # Warm retinal gradient with correlated R/G channels
    base = np.broadcast_to(120 + (0.2 * (yy - 256)).astype(np.float32), (512, 512))
    arr[mask, 0] = np.clip(base[mask] + 55, 0, 255).astype(np.uint8)
    arr[mask, 1] = np.clip(base[mask] * 0.72, 0, 255).astype(np.uint8)
    arr[mask, 2] = np.clip(base[mask] * 0.35, 0, 255).astype(np.uint8)
    ok, reasons, _ = check_is_fundus_like(Image.fromarray(arr, mode="RGB"))
    assert ok is True, reasons


def test_rejects_blue_landscape_like_image() -> None:
    arr = np.zeros((512, 512, 3), dtype=np.uint8)
    arr[:280, :] = (70, 140, 230)  # sky
    arr[280:, :] = (50, 150, 60)   # grass
    ok, reasons, _ = check_is_fundus_like(Image.fromarray(arr, mode="RGB"))
    assert ok is False
    assert reasons


def test_rejects_white_document_screenshot() -> None:
    arr = np.full((512, 512, 3), 250, dtype=np.uint8)
    arr[100:120, 40:460] = (30, 30, 30)
    ok, reasons, _ = check_is_fundus_like(Image.fromarray(arr, mode="RGB"))
    assert ok is False
    assert "white_background" in reasons[0]


def test_rejects_grayscale_image() -> None:
    g = np.tile(np.linspace(20, 200, 512, dtype=np.uint8), (512, 1))
    arr = np.stack([g, g, g], axis=-1)
    ok, reasons, _ = check_is_fundus_like(Image.fromarray(arr, mode="RGB"))
    assert ok is False
    assert "monochrome" in reasons[0]


def test_rejects_random_rgb_noise() -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    ok, reasons, _ = check_is_fundus_like(Image.fromarray(arr, mode="RGB"))
    assert ok is False
    assert reasons


def test_rejects_solid_flat_color() -> None:
    arr = np.full((512, 512, 3), (180, 90, 40), dtype=np.uint8)
    ok, reasons, _ = check_is_fundus_like(Image.fromarray(arr, mode="RGB"))
    assert ok is False
    assert "uniform" in reasons[0]
