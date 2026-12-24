"""WP8/WP9 unit tests: Grad-CAM overlay renderer, R2 corruptions, bundle assembly."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from glaucotrust.explain.gradcam import render_heatmap_overlay_png
from scripts.build_bundle import main as build_bundle_main
from scripts.run_r2_and_demo import R2_CONDITIONS, apply_r2_corruption


def test_gradcam_overlay_png_output() -> None:
    rgb = Image.fromarray(np.full((384, 384, 3), 120, dtype=np.uint8), mode="RGB")
    cam = np.linspace(0, 1, 12 * 12, dtype=np.float32).reshape(12, 12)
    out = render_heatmap_overlay_png(rgb, cam)
    assert out.startswith(b"\x89PNG\r\n\x1a\n")


def test_r2_conditions_match_master_plan_and_transform() -> None:
    kinds = {}
    for _, k, lv in R2_CONDITIONS:
        kinds.setdefault(k, []).append(lv)
    assert kinds["blur"] == [1.0, 2.0, 4.0]
    assert kinds["brightness"] == [0.6, 0.8, 1.2, 1.4]
    assert kinds["contrast"] == [0.6, 0.8, 1.2, 1.4]
    assert kinds["jpeg"] == [70.0, 50.0, 30.0]

    im = Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8), mode="RGB")
    for _, k, lv in R2_CONDITIONS:
        out = apply_r2_corruption(im, k, lv)
        assert out.size == (128, 128)


def test_build_bundle_verifies_all_required_files(tmp_path: Path) -> None:
    loc = tmp_path / "loc.safetensors"
    seg = tmp_path / "seg.safetensors"
    clf = tmp_path / "clf.safetensors"
    loc.write_bytes(b"LOC")
    seg.write_bytes(b"SEG")
    clf.write_bytes(b"CLF")
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"visual_only": {"temperature": 1.1, "max_prob_threshold_80pct": 0.55}}))
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "review_bounds_p01_p99": {
                    "laplacian_var_p01": 1.0,
                    "laplacian_var_p99": 100.0,
                    "brightness_p01": 20.0,
                    "brightness_p99": 220.0,
                    "contrast_p01": 5.0,
                    "contrast_p99": 60.0,
                }
            }
        )
    )
    out = tmp_path / "bundle"
    rc = build_bundle_main(
        [
            "--out-dir", str(out),
            "--localizer", str(loc),
            "--segmenter", str(seg),
            "--classifier", str(clf),
            "--calibration-json", str(cal),
            "--demo-meta-json", str(meta),
            "--git-commit", "deadbeef",
            "--fold-hash", "abc",
            "--data-hash", "def",
        ]
    )
    assert rc == 0
    assert (out / "manifest.json").is_file()
    assert (out / "policy.yaml").is_file()
    assert (out / "fusion.json").is_file()
