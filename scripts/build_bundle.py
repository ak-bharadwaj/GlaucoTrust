"""WP9 versioned §7 model bundle assembler (Master Plan §7; D14, D23).

Builds a self-contained bundle OUTSIDE Git containing:
  manifest.json, localizer.safetensors, segmenter.safetensors, classifier.safetensors,
  fusion.json, calibration.json, policy.yaml
and verifies it with verify_bundle_manifest().
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

from glaucotrust.contracts.schemas import CANONICAL_CLASS_ORDER, verify_bundle_manifest
from glaucotrust.preprocessing.validation import PREPROCESS_VERSION


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble and verify a GlaucoTrust §7 B1 model bundle.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--localizer", type=Path, required=True)
    parser.add_argument("--segmenter", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--calibration-json", type=Path, required=True)
    parser.add_argument("--demo-meta-json", type=Path, required=True)
    parser.add_argument("--git-commit", type=str, required=True)
    parser.add_argument("--fold-hash", type=str, required=True)
    parser.add_argument("--data-hash", type=str, required=True)
    parser.add_argument("--bundle-version", type=str, default="1.0.0-b1")
    args = parser.parse_args(argv)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.localizer, out / "localizer.safetensors")
    shutil.copy2(args.segmenter, out / "segmenter.safetensors")
    shutil.copy2(args.classifier, out / "classifier.safetensors")

    cal = json.loads(args.calibration_json.read_text(encoding="utf-8"))
    demo_meta = json.loads(args.demo_meta_json.read_text(encoding="utf-8"))
    bounds = demo_meta["review_bounds_p01_p99"]

    (out / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    fusion = {
        "enabled": False,
        "reason": "G3 failed (D23); bundle ships B1 visual-only path. M1/M2 exploratory only.",
        "coefficients": [],
    }
    (out / "fusion.json").write_text(json.dumps(fusion, indent=2) + "\n", encoding="utf-8")

    policy = {
        "policy_version": "1.0.0-b1",
        "bundle_model_path": "B1",
        "class_order": list(CANONICAL_CLASS_ORDER),
        "upload_limits": {
            "max_file_bytes": 10485760,
            "allowed_mime_types": ["image/jpeg", "image/png"],
            "min_short_side_px": 512,
            "max_total_pixels": 25000000,
        },
        "quality_gate": {
            "reject_mean_brightness_min": 10.0,
            "reject_mean_brightness_max": 245.0,
            "review_bounds_source": "run_train_fundus_mask_p01_p99",
            "laplacian_var_p01": round(float(bounds["laplacian_var_p01"]), 6),
            "laplacian_var_p99": round(float(bounds["laplacian_var_p99"]), 6),
            "brightness_p01": round(float(bounds["brightness_p01"]), 6),
            "brightness_p99": round(float(bounds["brightness_p99"]), 6),
            "contrast_p01": round(float(bounds["contrast_p01"]), 6),
            "contrast_p99": round(float(bounds["contrast_p99"]), 6),
        },
        "localization": {"min_disc_area_fraction": 0.001, "crop_scale": 3.0},
        "anatomy": {"tta_k": 16, "outside_cup_max_fraction": 0.05, "min_valid_rate": 0.80},
        "referral": {
            "target_coverage": 0.80,
            "fusion_max_prob_threshold": None,
            "visual_only_max_prob_threshold": cal["visual_only"]["max_prob_threshold_80pct"],
            "forced_referral_conditions": [
                "quality_review",
                "quality_reject",
                "anatomy_unavailable",
                "localization_failed",
            ],
        },
    }
    (out / "policy.yaml").write_text(yaml.safe_dump(policy, sort_keys=False), encoding="utf-8")

    files = (
        "localizer.safetensors",
        "segmenter.safetensors",
        "classifier.safetensors",
        "fusion.json",
        "calibration.json",
        "policy.yaml",
    )
    manifest = {
        "bundle_version": args.bundle_version,
        "preprocess_version": PREPROCESS_VERSION,
        "commit": args.git_commit,
        "data_hash": args.data_hash,
        "fold_hash": args.fold_hash,
        "class_order": list(CANONICAL_CLASS_ORDER),
        "checksums": {name: _sha256(out / name) for name in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    verify_bundle_manifest(out)
    print(json.dumps({"bundle_verified": True, "out_dir": str(out), "checksums": manifest["checksums"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
