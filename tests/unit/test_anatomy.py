"""WP6 unit tests for TTA round-trips, synthetic circle vCDR, validity rules, and D12 stats."""

from __future__ import annotations

import numpy as np
from PIL import Image

from glaucotrust.anatomy.vcdr import (
    compute_sample_vcdr,
    render_mask_overlay_png,
    render_tta_spread_png,
    summarize_tta_samples,
)
from glaucotrust.uncertainty.tta import (
    apply_tta_forward,
    build_tta_schedule,
    invert_tta_prob_map,
)


def _circle_mask(h: int, w: int, cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r**2).astype(np.uint8)


def test_tta_schedule_exact_16_combos() -> None:
    sched = build_tta_schedule()
    assert len(sched) == 16
    assert {c.hflip for c in sched} == {False, True}
    assert {c.rotation_deg for c in sched} == {-10.0, -5.0, 5.0, 10.0}
    assert {c.gamma for c in sched} == {0.9, 1.1}


def test_tta_inverse_round_trip_all_16_configs() -> None:
    # Off-center asymmetric marker to catch any flip or sign error in rotation
    base = np.zeros((128, 128), dtype=np.float32)
    base[40:70, 55:85] = 1.0
    rgb = Image.fromarray((base * 255).astype(np.uint8)).convert("RGB")
    for cfg in build_tta_schedule():
        fwd_rgb = apply_tta_forward(rgb, cfg)
        fwd_prob = np.asarray(fwd_rgb.convert("L"), dtype=np.float32) / 255.0
        inv_prob = invert_tta_prob_map(fwd_prob, cfg)
        inv_bin = (inv_prob >= 0.5).astype(np.uint8)
        gt_bin = (base >= 0.5).astype(np.uint8)
        inter = int((inv_bin & gt_bin).sum())
        dice = 2.0 * inter / float(inv_bin.sum() + gt_bin.sum())
        assert dice >= 0.96, f"Round-trip failed for {cfg}: dice={dice}"


def test_synthetic_concentric_circles_known_vcdr() -> None:
    disc = _circle_mask(256, 256, 128, 128, 60)
    cup = _circle_mask(256, 256, 128, 128, 30)
    res = compute_sample_vcdr(disc, cup, crop_box_xyxy=(0, 0, 256, 256))
    assert res["valid"] is True
    # Inclusive vertical extent: (188-68+1)=121, (158-98+1)=61 -> 61/121
    assert abs(res["vcdr"] - (61.0 / 121.0)) < 1e-6


def test_invalid_masks_flagged_correctly() -> None:
    disc = _circle_mask(128, 128, 64, 64, 30)
    empty = np.zeros((128, 128), dtype=np.uint8)
    assert compute_sample_vcdr(empty, disc)["reason"] == "empty_disc"
    assert compute_sample_vcdr(disc, empty)["reason"] == "empty_cup"

    # Cup sticking out > 5% outside disc
    cup_out = _circle_mask(128, 128, 64, 92, 16)
    res_out = compute_sample_vcdr(disc, cup_out, crop_box_xyxy=(0, 0, 128, 128))
    assert res_out["valid"] is False
    assert res_out["reason"] == "cup_outside_disc_gt_0_05"

    # Disc touching crop border
    disc_edge = _circle_mask(128, 128, 64, 20, 25)
    cup_in = _circle_mask(128, 128, 64, 20, 10)
    res_edge = compute_sample_vcdr(disc_edge, cup_in, crop_box_xyxy=(0, 0, 128, 128))
    assert res_edge["valid"] is False
    assert res_edge["reason"] == "disc_touches_crop_border"


def test_summarize_tta_ddof0_linear_quantiles_and_null_below_80pct() -> None:
    disc = _circle_mask(128, 128, 64, 64, 35)
    # 12 valid (0.75 < 0.80) -> MUST be unavailable with null metrics (never 0!)
    samples_12 = [(disc, _circle_mask(128, 128, 64, 64, 15)) for _ in range(12)] + [
        (disc, np.zeros_like(disc)) for _ in range(4)
    ]
    anat_unavail, _ = summarize_tta_samples(samples_12, crop_box_xyxy=(0, 0, 128, 128))
    assert anat_unavail.status == "unavailable"
    assert anat_unavail.vcdr_mean is None
    assert anat_unavail.vcdr_std is None
    assert anat_unavail.vcdr_tta_q05_q95 is None
    assert anat_unavail.valid_rate == 0.75

    # 13 valid (0.8125 >= 0.80) -> available with exact ddof=0 std & linear quantiles
    radii = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
    samples_13 = [(disc, _circle_mask(128, 128, 64, 64, r)) for r in radii] + [
        (disc, np.zeros_like(disc)) for _ in range(3)
    ]
    anat_ok, diag = summarize_tta_samples(samples_13, crop_box_xyxy=(0, 0, 128, 128))
    assert anat_ok.status == "available"
    vals = np.array(diag["valid_vcdrs"], dtype=np.float64)
    assert abs(anat_ok.vcdr_mean - float(vals.mean())) < 1e-5
    assert abs(anat_ok.vcdr_std - float(vals.std(ddof=0))) < 1e-5
    assert abs(anat_ok.vcdr_tta_q05_q95[0] - float(np.quantile(vals, 0.05, method="linear"))) < 1e-5
    assert abs(anat_ok.vcdr_tta_q05_q95[1] - float(np.quantile(vals, 0.95, method="linear"))) < 1e-5


def test_render_overlay_and_spread_png() -> None:
    rgb = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8), mode="RGB")
    m1 = _circle_mask(64, 64, 32, 32, 15)
    m2 = _circle_mask(64, 64, 32, 32, 18)
    ov = render_mask_overlay_png(rgb, m1)
    sp = render_tta_spread_png(rgb, [m1, m2])
    assert ov.startswith(b"\x89PNG\r\n\x1a\n")
    assert sp.startswith(b"\x89PNG\r\n\x1a\n")
