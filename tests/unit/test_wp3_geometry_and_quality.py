"""Unit tests for WP3 shared geometry, quality gate, and Chákṣu manifest/split builder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glaucotrust.contracts.schemas import QualityGateConfig
from glaucotrust.preprocessing.geometry import (
    binary_dice_and_iou,
    compute_disc_bbox_and_crop,
    extract_square_crop,
    extract_square_mask_crop,
    imagenet_normalize,
    invert_crop_array,
    invert_letterbox_array,
    is_full_mask_inside_box,
    letterbox_image,
    letterbox_mask,
)
from glaucotrust.quality.gate import FundusQualityService, fit_review_bounds

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "build_chaksu_manifest.py"
SPEC = importlib.util.spec_from_file_location("glaucotrust_build_chaksu", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
bcm = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bcm
SPEC.loader.exec_module(bcm)


def test_letterbox_round_trip_preserves_disc_mask() -> None:
    w, h = 800, 600
    rgb = Image.fromarray(np.full((h, w, 3), 120, dtype=np.uint8), mode="RGB")
    lb_img, lb_tf = letterbox_image(rgb, size=512)
    assert lb_img.size == (512, 512)

    gt = np.zeros((h, w), dtype=np.uint8)
    gt[220:340, 320:440] = 1
    lb_m = letterbox_mask(gt, size=512)
    inv_m = invert_letterbox_array(lb_m, lb_tf, is_mask=True)
    assert inv_m.shape == (h, w)
    dice, iou = binary_dice_and_iou(inv_m, gt)
    assert dice > 0.98
    assert iou > 0.96


def test_crop_round_trip_and_min_area_rule() -> None:
    w, h = 640, 480
    img = Image.fromarray(np.full((h, w, 3), 100, dtype=np.uint8), mode="RGB")

    # Too-small disc (< 0.1% of image area) MUST fail localisation
    tiny = np.zeros((h, w), dtype=np.uint8)
    tiny[100:110, 100:110] = 1  # 100 / 307200 = 0.000325 < 0.001
    ok_tiny, box_t, crop_t, frac_t = compute_disc_bbox_and_crop(tiny)
    assert not ok_tiny
    assert box_t is None and crop_t is None
    assert frac_t < 0.001

    # Valid disc near image edge tests black-padding + exact inverse crop
    disc = np.zeros((h, w), dtype=np.uint8)
    disc[20:100, 20:100] = 1  # 6400 / 307200 = 2.08%
    ok, disc_box, crop_box, frac = compute_disc_bbox_and_crop(disc, crop_scale=3.0)
    assert ok and disc_box is not None and crop_box is not None
    assert frac > 0.02
    assert is_full_mask_inside_box(disc, crop_box)

    crop_img, crop_tf = extract_square_crop(img, crop_box, out_size=512)
    assert crop_img.size == (512, 512)
    crop_mask = extract_square_mask_crop(disc, crop_box, out_size=512)
    inv_mask = invert_crop_array(crop_mask, crop_tf, is_mask=True)
    assert inv_mask.shape == (h, w)
    dice, _ = binary_dice_and_iou(inv_mask, disc)
    assert dice > 0.99

    # Check ImageNet normalization output shape & dtype
    x = imagenet_normalize(crop_img)
    assert x.shape == (3, 512, 512)
    assert x.dtype == np.float32


def test_quality_gate_reject_review_and_pass() -> None:
    dark = Image.fromarray(np.full((512, 512, 3), 5, dtype=np.uint8), mode="RGB")
    bright = Image.fromarray(np.full((512, 512, 3), 250, dtype=np.uint8), mode="RGB")
    small = Image.fromarray(np.full((256, 512, 3), 128, dtype=np.uint8), mode="RGB")
    svc = FundusQualityService()
    assert svc.assess(dark).status == "reject"
    assert svc.assess(bright).status == "reject"
    assert svc.assess(small).status == "reject"

    rng = np.random.default_rng(0)
    good_imgs = [
        Image.fromarray(rng.integers(90, 160, size=(512, 512, 3), dtype=np.uint8), mode="RGB")
        for _ in range(15)
    ]
    bounds = fit_review_bounds(good_imgs)
    cfg = QualityGateConfig(**bounds)
    bounded_svc = FundusQualityService(cfg)
    assert sum(bounded_svc.assess(im).status == "pass" for im in good_imgs) >= 10

    # Flat uniform image has zero contrast/laplacian -> MUST trigger review (not reject)
    flat = Image.fromarray(np.full((512, 512, 3), 125, dtype=np.uint8), mode="RGB")
    res_flat = bounded_svc.assess(flat)
    assert res_flat.status == "review"
    assert "contrast_below_p01" in res_flat.reasons


def test_chaksu_option_a_split_stratifies_camera_and_groups_bosch_patients() -> None:
    rows = []
    # 20 Bosch images = 10 P<n> pairs
    for p in range(1, 11):
        for idx in (1, 2):
            rows.append(
                {
                    "image_id": f"chaksu_train_bosch_P{p}_Image{idx}",
                    "camera": "Bosch",
                    "patient_id": f"chaksu_bosch_P{p}",
                    "patient_id_known": True,
                    "image_path": f"images/train/Bosch/P{p}_Image{idx}.JPG",
                    "disc_mask_path": f"staple/train/Bosch/disc/P{p}_Image{idx}.png",
                }
            )
    # 20 Forus + 40 Remidio image-level
    for i in range(20):
        rows.append(
            {
                "image_id": f"chaksu_train_forus_{i}",
                "camera": "Forus",
                "patient_id": f"chaksu_train_forus_{i}",
                "patient_id_known": False,
                "image_path": f"images/train/Forus/{i}.png",
                "disc_mask_path": f"staple/train/Forus/disc/{i}.png",
            }
        )
    for i in range(40):
        rows.append(
            {
                "image_id": f"chaksu_train_remidio_{i}",
                "camera": "Remidio",
                "patient_id": f"chaksu_train_remidio_{i}",
                "patient_id_known": False,
                "image_path": f"images/train/Remidio/{i}.JPG",
                "disc_mask_path": f"staple/train/Remidio/disc/{i}.png",
            }
        )

    role_by_id, summary = bcm.split_chaksu_option_a(rows, val_fraction=0.15, seed=42)
    assert summary["patient_overlap_count"] == 0
    assert summary["papila_paths_present"] == 0
    assert summary["known_patient_id_rows"] == 20
    assert summary["missing_patient_id_rows_image_level"] == 60
    # Every Bosch P<n> pair MUST stay in the same split
    for p in range(1, 11):
        assert role_by_id[f"chaksu_train_bosch_P{p}_Image1"] == role_by_id[f"chaksu_train_bosch_P{p}_Image2"]
    # Every camera gets at least 1 val image
    for cam in ("Bosch", "Forus", "Remidio"):
        assert summary["by_camera"][cam]["val"] >= 1

    # PAPILA leakage MUST raise hard error
    bad = [{**rows[0], "image_path": "papila/FundusImages/RET001OD.jpg"}]
    with pytest.raises(RuntimeError, match="PAPILA"):
        bcm.split_chaksu_option_a(bad)
