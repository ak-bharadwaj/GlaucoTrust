"""Unit tests for approved D14 Pydantic contracts, bundle verification, and upload validation."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

from glaucotrust.contracts import (
    CANONICAL_CLASS_ORDER,
    BundleManifest,
    BundleValidationError,
    LocalizationResult,
    ManifestRow,
    PolicyConfig,
    PredictionResult,
    PredictResponse,
    QualityResult,
    QualityScores,
    ReferralResult,
    verify_bundle_manifest,
)
from glaucotrust.contracts.schemas import AnatomyResult
from glaucotrust.preprocessing import (
    UploadValidationError,
    sniff_image_type,
    validate_and_reencode_upload,
)
from tests.fixtures.synthetic import make_jpeg_with_exif_bytes, make_png_bytes


def test_stub_policy_yaml_matches_d14_schema() -> None:
    policy_path = Path(__file__).resolve().parents[2] / "configs" / "policy.stub.yaml"
    raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    cfg = PolicyConfig.model_validate(raw)
    assert tuple(cfg.class_order) == ("healthy", "glaucoma", "suspect")
    assert cfg.quality_gate.review_bounds_source == "run_train_fundus_mask_p01_p99"
    assert cfg.anatomy.tta_k == 16
    assert cfg.referral.target_coverage == 0.80


def test_canonical_class_order_and_policy_rejection() -> None:
    assert CANONICAL_CLASS_ORDER == ("healthy", "glaucoma", "suspect")
    with pytest.raises(ValidationError, match="class_order"):
        PolicyConfig(
            policy_version="1.0.0",
            bundle_model_path="B1",
            class_order=["normal", "glaucoma", "suspect"],  # type: ignore[list-item]
        )
    with pytest.raises(ValidationError, match="class_order"):
        BundleManifest(
            bundle_version="1.0.0",
            preprocess_version="1.0.0",
            commit="abc",
            data_hash="h",
            fold_hash="f",
            class_order=["healthy", "suspect", "glaucoma"],
            checksums={},
        )


def test_predict_response_state_matrix_invariants() -> None:
    scores = QualityScores(width_px=512, height_px=512, mean_brightness=128.0)

    # Localisation failure MUST have prediction=None and forced review referral
    loc_fail = PredictResponse(
        request_id="r1",
        status="completed",
        quality=QualityResult(status="pass", scores=scores),
        localization=LocalizationResult(status="failed", reason="too_small"),
        referral=ReferralResult(status="review", reasons=["localization_failed"], forced=True),
        prediction=None,
        anatomy=AnatomyResult(status="not_run"),
        artifacts={},
        bundle_version="0.0.0-stub",
    )
    assert loc_fail.prediction is None
    assert loc_fail.referral.status == "review"

    # Non-null prediction on localization failure MUST fail validation
    bad_pred = PredictionResult.model_validate(
        {
            "class": "healthy",
            "probabilities": {"healthy": 0.8, "glaucoma": 0.1, "suspect": 0.1},
            "calibrated": True,
            "path": "visual_only",
        }
    )
    with pytest.raises(ValidationError, match="localization failure requires prediction to be null"):
        PredictResponse(
            request_id="r2",
            status="completed",
            quality=QualityResult(status="pass", scores=scores),
            localization=LocalizationResult(status="failed"),
            referral=ReferralResult(status="review", reasons=["localization_failed"], forced=True),
            prediction=bad_pred,
            anatomy=AnatomyResult(status="not_run"),
            artifacts={},
            bundle_version="0.0.0-stub",
        )

    # Disallowed artifact name rejected
    with pytest.raises(ValidationError, match="Disallowed artifact name"):
        PredictResponse(
            request_id="r3",
            status="completed",
            quality=QualityResult(status="pass", scores=scores),
            localization=LocalizationResult(status="ok"),
            referral=ReferralResult(status="auto"),
            prediction=bad_pred,
            anatomy=AnatomyResult(status="available", vcdr_mean=0.45, vcdr_std=0.02, vcdr_tta_q05_q95=(0.4, 0.5), valid_rate=1.0, n_valid=16),
            artifacts={"secret": "/x"},
            bundle_version="0.0.0-stub",
        )


def test_manifest_row_enums_and_exclusions() -> None:
    ok_row = ManifestRow(
        image_id="RET002OD",
        dataset_id="papila",
        dataset_version="papila-v2",
        patient_id="RET002",
        eye="OD",
        label_raw="2",
        label_mapped="suspect",
        image_path="papila/FundusImages/RET002OD.jpg",
        sha256="A" * 64,
        role="classification_and_seg_eval",
        outer_fold_s11=0,
        outer_fold_s22=1,
        outer_fold_s33=2,
    )
    assert ok_row.label_mapped == "suspect"

    # Excluded/replaced datasets (G1020, REFUGE2, REFUGE1) rejected by schema
    for bad_ds, bad_ver in (
        ("g1020", "papila-v2"),
        ("refuge2", "papila-v2"),
        ("refuge1", "refuge1-miccai2018"),
    ):
        with pytest.raises(ValidationError):
            ManifestRow(
                image_id="G1",
                dataset_id=bad_ds,  # type: ignore[arg-type]
                dataset_version=bad_ver,  # type: ignore[arg-type]
                patient_id="P1",
                image_path="x",
                sha256="B" * 64,
                role="ext_seg_train",
            )

    # Chákṣu v2 accepted for external segmentation rows
    chaksu_row = ManifestRow(
        image_id="chaksu_train_bosch_P8_Image1",
        dataset_id="chaksu",
        dataset_version="chaksu-v2",
        patient_id="chaksu_bosch_P8",
        image_path="chaksu/images/train/Bosch/P8_Image1.JPG",
        sha256="C" * 64,
        role="ext_seg_train",
    )
    assert chaksu_row.dataset_id == "chaksu"
    assert chaksu_row.dataset_version == "chaksu-v2"

    # Mismatched dataset_id <-> dataset_version rejected
    with pytest.raises(ValidationError, match="requires dataset_version"):
        ManifestRow(
            image_id="C1",
            dataset_id="chaksu",
            dataset_version="papila-v2",
            patient_id="P1",
            image_path="x",
            sha256="C" * 64,
            role="ext_seg_train",
        )

    # Label mismatch rejected
    with pytest.raises(ValidationError, match="label_raw=0 requires label_mapped='healthy'"):
        ManifestRow(
            image_id="RET002OD",
            dataset_id="papila",
            dataset_version="papila-v2",
            patient_id="RET002",
            eye="OD",
            label_raw="0",
            label_mapped="glaucoma",
            image_path="x",
            sha256="A" * 64,
            role="classification_and_seg_eval",
        )

    # Outer fold disallowed on external segmentation rows
    with pytest.raises(ValidationError, match="outer folds"):
        ManifestRow(
            image_id="C1",
            dataset_id="chaksu",
            dataset_version="chaksu-v2",
            patient_id="P1",
            image_path="x",
            sha256="C" * 64,
            role="ext_seg_train",
            outer_fold_s11=0,
        )


def test_verify_bundle_manifest_detects_bad_checksum_and_class_order(tmp_path: Path) -> None:
    policy_path = Path(__file__).resolve().parents[2] / "configs" / "policy.stub.yaml"
    policy_bytes = policy_path.read_bytes()
    bundle_files = {
        "localizer.safetensors": b"fake-localizer",
        "segmenter.safetensors": b"fake-segmenter",
        "classifier.safetensors": b"fake-weight-bytes",
        "fusion.json": b"{}",
        "calibration.json": b"{}",
        "policy.yaml": policy_bytes,
    }
    checksums: dict[str, str] = {}
    for name, payload in bundle_files.items():
        (tmp_path / name).write_bytes(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest().upper()
    manifest = {
        "bundle_version": "0.1.0-test",
        "preprocess_version": "wp1-stub-1.0.0",
        "commit": "abc123",
        "data_hash": "dhash",
        "fold_hash": "fhash",
        "class_order": ["healthy", "glaucoma", "suspect"],
        "checksums": checksums,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded_manifest, loaded_policy = verify_bundle_manifest(tmp_path)
    assert loaded_manifest.bundle_version == "0.1.0-test"
    assert loaded_policy.bundle_model_path == "B1"

    # Tampered file MUST fail checksum verification
    (tmp_path / "classifier.safetensors").write_bytes(b"TAMPERED")
    with pytest.raises(BundleValidationError, match="Checksum mismatch"):
        verify_bundle_manifest(tmp_path)

    # Restore weights, tamper class_order in manifest -> MUST fail
    (tmp_path / "classifier.safetensors").write_bytes(b"fake-weight-bytes")
    manifest["class_order"] = ["healthy", "suspect", "glaucoma"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleValidationError, match="Invalid bundle manifest"):
        verify_bundle_manifest(tmp_path)


def test_verify_bundle_manifest_requires_all_section7_files(tmp_path: Path) -> None:
    """Regression test (fails on a46bb38): omitting any required §7 bundle file must fail."""
    policy_path = Path(__file__).resolve().parents[2] / "configs" / "policy.stub.yaml"
    policy_bytes = policy_path.read_bytes()
    (tmp_path / "policy.yaml").write_bytes(policy_bytes)
    (tmp_path / "classifier.safetensors").write_bytes(b"fake-weight-bytes")
    manifest = {
        "bundle_version": "0.1.0-incomplete",
        "preprocess_version": "wp1-stub-1.0.0",
        "commit": "abc123",
        "data_hash": "dhash",
        "fold_hash": "fhash",
        "class_order": ["healthy", "glaucoma", "suspect"],
        "checksums": {
            "policy.yaml": hashlib.sha256(policy_bytes).hexdigest().upper(),
            "classifier.safetensors": hashlib.sha256(b"fake-weight-bytes").hexdigest().upper(),
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleValidationError, match="Missing required §7 bundle file"):
        verify_bundle_manifest(tmp_path)


def test_upload_validation_magic_bytes_exif_strip_and_dimensions() -> None:
    assert sniff_image_type(make_png_bytes(512, 512)) == "image/png"
    assert sniff_image_type(make_jpeg_with_exif_bytes(512, 512)) == "image/jpeg"

    with pytest.raises(UploadValidationError) as exc_type:
        sniff_image_type(b"GIF89a...")
    assert exc_type.value.http_status == 415
    assert exc_type.value.code == "UNSUPPORTED_TYPE"

    # EXIF stripped after re-encode
    clean = validate_and_reencode_upload(make_jpeg_with_exif_bytes(512, 512))
    buf = io.BytesIO()
    clean.image.save(buf, format="PNG")
    with Image.open(io.BytesIO(buf.getvalue())) as check_im:
        assert len(check_im.getexif()) == 0

    # Undersized (<512 px) -> 422 BAD_DIMENSIONS
    with pytest.raises(UploadValidationError) as exc_small:
        validate_and_reencode_upload(make_png_bytes(256, 512))
    assert exc_small.value.http_status == 422
    assert exc_small.value.code == "BAD_DIMENSIONS"

    # Oversized (>25 MP) -> 422 BAD_DIMENSIONS (checked pre-decode)
    with pytest.raises(UploadValidationError) as exc_big:
        validate_and_reencode_upload(make_png_bytes(512, 512), max_total_pixels=100_000)
    assert exc_big.value.http_status == 422
    assert exc_big.value.code == "BAD_DIMENSIONS"

    # Corrupt PNG magic bytes -> 400 INVALID_IMAGE
    with pytest.raises(UploadValidationError) as exc_corrupt:
        validate_and_reencode_upload(b"\x89PNG\r\n\x1a\nCORRUPT")
    assert exc_corrupt.value.http_status == 400
    assert exc_corrupt.value.code == "INVALID_IMAGE"
