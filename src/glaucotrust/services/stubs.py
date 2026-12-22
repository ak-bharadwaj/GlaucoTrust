"""WP1 deterministic stub pipeline for application wiring and contract tests ONLY.

WARNING: Stub outputs are NOT model predictions and must NEVER be written to reports/
or treated as experimental evidence (Master Plan §2 Rule 6).
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.contracts.schemas import (
    ALLOWED_ARTIFACT_NAMES,
    CANONICAL_CLASS_ORDER,
    AnatomyResult,
    LocalizationResult,
    PredictionResult,
    PredictResponse,
    QualityResult,
    QualityScores,
    ReferralReason,
    ReferralResult,
)
from glaucotrust.preprocessing.validation import (
    PREPROCESS_VERSION,
    ValidatedUpload,
    validate_and_reencode_upload,
)

DEFAULT_STUB_POLICY_YAML = """policy_version: "1.0.0-stub"
bundle_model_path: "B1"
class_order: ["healthy", "glaucoma", "suspect"]
upload_limits:
  max_file_bytes: 10485760
  allowed_mime_types: ["image/jpeg", "image/png"]
  min_short_side_px: 512
  max_total_pixels: 25000000
quality_gate:
  reject_mean_brightness_min: 10.0
  reject_mean_brightness_max: 245.0
  review_bounds_source: "run_train_fundus_mask_p01_p99"
  laplacian_var_p01: null
  laplacian_var_p99: null
  brightness_p01: null
  brightness_p99: null
  contrast_p01: null
  contrast_p99: null
localization:
  min_disc_area_fraction: 0.001
  crop_scale: 3.0
anatomy:
  tta_k: 16
  outside_cup_max_fraction: 0.05
  min_valid_rate: 0.80
referral:
  target_coverage: 0.80
  fusion_max_prob_threshold: null
  visual_only_max_prob_threshold: null
  forced_referral_conditions:
    - "quality_review"
    - "quality_reject"
    - "anatomy_unavailable"
    - "localization_failed"
"""


def generate_stub_bundle(bundle_dir: Path, *, bundle_model_path: str = "B1") -> Path:
    """Create a complete §7 stub model bundle OUTSIDE Git for verify_bundle_manifest()."""
    target = Path(bundle_dir)
    target.mkdir(parents=True, exist_ok=True)
    policy_text = DEFAULT_STUB_POLICY_YAML.replace(
        'bundle_model_path: "B1"',
        f'bundle_model_path: "{bundle_model_path}"',
    )
    files: dict[str, bytes] = {
        "localizer.safetensors": b"STUB_LOCALIZER_PLACEHOLDER_NOT_A_MODEL",
        "segmenter.safetensors": b"STUB_SEGMENTER_PLACEHOLDER_NOT_A_MODEL",
        "classifier.safetensors": b"STUB_CLASSIFIER_PLACEHOLDER_NOT_A_MODEL",
        "fusion.json": json.dumps({"stub": True, "coefficients": []}).encode("utf-8"),
        "calibration.json": json.dumps({"stub": True, "temperatures": {}}).encode("utf-8"),
        "policy.yaml": policy_text.encode("utf-8"),
    }
    checksums: dict[str, str] = {}
    for name, payload in files.items():
        (target / name).write_bytes(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest().upper()
    manifest = {
        "bundle_version": "0.0.0-stub",
        "preprocess_version": PREPROCESS_VERSION,
        "commit": "stub",
        "data_hash": "stub-no-data",
        "fold_hash": "stub-no-folds",
        "class_order": list(CANONICAL_CLASS_ORDER),
        "checksums": checksums,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target


def _make_stub_png(size: tuple[int, int], fill_rgb: tuple[int, int, int]) -> bytes:
    """Generate a lossless 8-bit RGB PNG with zero EXIF/metadata chunks."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = fill_rgb
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class StubArtifactStore:
    """File-backed artifact store using generated UUID directories and strict allowlist."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save(self, request_id: str, name: str, png_bytes: bytes) -> str:
        if name not in ALLOWED_ARTIFACT_NAMES:
            raise ValueError(f"Disallowed artifact name: {name!r}")
        req_dir = self.root_dir / request_id
        req_dir.mkdir(parents=True, exist_ok=True)
        (req_dir / f"{name}.png").write_bytes(png_bytes)
        return f"/api/v1/results/{request_id}/artifacts/{name}"

    def load(self, request_id: str, name: str) -> bytes | None:
        if name not in ALLOWED_ARTIFACT_NAMES:
            return None
        if "/" in request_id or "\\" in request_id or ".." in request_id:
            return None
        target = self.root_dir / request_id / f"{name}.png"
        if not target.is_file():
            return None
        return target.read_bytes()


class StubQualityService:
    def __init__(self, *, scenario: str = "auto") -> None:
        self.scenario = scenario

    def assess_upload(self, upload: ValidatedUpload) -> QualityResult:
        scores = QualityScores(
            width_px=upload.width_px,
            height_px=upload.height_px,
            mean_brightness=round(upload.mean_brightness, 3),
            contrast_std=round(upload.contrast_std, 3),
            laplacian_var=None,
        )
        if upload.mean_brightness < 10.0:
            return QualityResult(status="reject", scores=scores, reasons=["too_dark"])
        if upload.mean_brightness > 245.0:
            return QualityResult(status="reject", scores=scores, reasons=["too_bright"])
        if self.scenario == "quality_review":
            return QualityResult(status="review", scores=scores, reasons=["stub_quality_review"])
        return QualityResult(status="pass", scores=scores, reasons=[])

    def assess(self, img: Image.Image) -> QualityResult:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        gray = arr.mean(axis=2)
        upload = ValidatedUpload(
            image=img,
            content_type="image/png",
            sha256="",
            width_px=img.width,
            height_px=img.height,
            mean_brightness=float(gray.mean()),
            contrast_std=float(gray.std()),
        )
        return self.assess_upload(upload)


class StubLocalizer:
    def __init__(self, *, scenario: str = "auto") -> None:
        self.scenario = scenario

    def find_disc(
        self, img: Image.Image
    ) -> tuple[LocalizationResult, Image.Image | None, dict[str, Any]]:
        if self.scenario == "localization_failed":
            return (
                LocalizationResult(
                    status="failed",
                    reason="stub_no_disc_component_ge_0.1pct",
                ),
                None,
                {},
            )
        w, h = img.size
        cx, cy = w // 2, h // 2
        half = min(w, h) // 10
        disc_box = (cx - half, cy - half, cx + half, cy + half)
        crop_half = min(half * 3, min(w, h) // 2)
        crop_box = (cx - crop_half, cy - crop_half, cx + crop_half, cy + crop_half)
        crop = img.crop(crop_box).resize((512, 512))
        return (
            LocalizationResult(
                status="ok",
                disc_box_xyxy=disc_box,
                crop_box_xyxy=crop_box,
                disc_area_fraction=round(((2 * half) ** 2) / float(w * h), 6),
            ),
            crop,
            {"crop_box_xyxy": crop_box},
        )


class StubSegmenter:
    def samples(self, crop: Image.Image, k: int = 16) -> list[tuple[Any, Any]]:
        return [(None, None) for _ in range(k)]


class StubAnatomy:
    def __init__(self, *, scenario: str = "auto") -> None:
        self.scenario = scenario

    def summarize(self, samples: list[tuple[Any, Any]]) -> AnatomyResult:
        if self.scenario == "anatomy_unavailable":
            return AnatomyResult(
                status="unavailable",
                vcdr_mean=None,
                vcdr_std=None,
                vcdr_tta_q05_q95=None,
                valid_rate=0.5,
                n_valid=8,
                n_total=len(samples),
            )
        return AnatomyResult(
            status="available",
            vcdr_mean=0.45,
            vcdr_std=0.02,
            vcdr_tta_q05_q95=(0.42, 0.48),
            valid_rate=1.0,
            n_valid=len(samples),
            n_total=len(samples),
        )


class StubClassifier:
    def predict(self, crop: Image.Image) -> tuple[float, float, float]:
        return (1.2, -0.5, -0.2)


class StubDecisionService:
    def __init__(self, *, scenario: str = "auto", bundle_model_path: str = "B1") -> None:
        self.scenario = scenario
        self.bundle_model_path = bundle_model_path

    def decide(
        self,
        visual_logits: tuple[float, float, float],
        anatomy: AnatomyResult,
        quality: QualityResult,
    ) -> tuple[PredictionResult, ReferralResult]:
        reasons: list[ReferralReason] = []
        forced = False
        if quality.status == "review":
            reasons.append("quality_review")
            forced = True
        if anatomy.status == "unavailable":
            reasons.append("anatomy_unavailable")
            forced = True
            path = "visual_only_fallback" if self.bundle_model_path == "M2" else "visual_only"
        elif self.bundle_model_path == "B1":
            path = "visual_only"
        else:
            path = "fusion"

        if self.scenario == "low_confidence":
            probs = {"healthy": 0.40, "glaucoma": 0.30, "suspect": 0.30}
            reasons.append("low_confidence")
        else:
            probs = {"healthy": 0.80, "glaucoma": 0.08, "suspect": 0.12}

        pred = PredictionResult.model_validate(
            {
                "class": "healthy",
                "probabilities": probs,
                "calibrated": True,
                "temperature": 1.0,
                "path": path,
            }
        )
        referral = ReferralResult(
            status="review" if reasons else "auto",
            reasons=reasons,
            forced=forced,
        )
        return pred, referral


class StubExplainer:
    def gradcam(self, crop: Image.Image, class_id: int) -> tuple[bytes, str]:
        return _make_stub_png((384, 384), (160, 90, 40)), "conv_head"


class StubReportBuilder:
    def build(
        self,
        *,
        request_id: str,
        status: str,
        quality: QualityResult,
        localization: LocalizationResult,
        referral: ReferralResult,
        prediction: PredictionResult | None,
        anatomy: AnatomyResult,
        artifacts: dict[str, str],
        bundle_version: str,
    ) -> PredictResponse:
        return PredictResponse(
            request_id=request_id,
            status=status,  # type: ignore[arg-type]
            quality=quality,
            localization=localization,
            referral=referral,
            prediction=prediction,
            anatomy=anatomy,
            artifacts=artifacts,
            bundle_version=bundle_version,
        )


class StubInferenceService:
    """End-to-end deterministic WP1 stub pipeline implementing all 8 §7 module contracts."""

    def __init__(
        self,
        artifact_store: StubArtifactStore,
        *,
        bundle_version: str = "0.0.0-stub",
        bundle_model_path: str = "B1",
        scenario: str = "auto",
    ) -> None:
        self.artifact_store = artifact_store
        self.bundle_version = bundle_version
        self.bundle_model_path = bundle_model_path
        self.scenario = scenario
        self.quality = StubQualityService(scenario=scenario)
        self.localizer = StubLocalizer(scenario=scenario)
        self.segmenter = StubSegmenter()
        self.anatomy = StubAnatomy(scenario=scenario)
        self.classifier = StubClassifier()
        self.decision = StubDecisionService(
            scenario=scenario,
            bundle_model_path=bundle_model_path,
        )
        self.explainer = StubExplainer()
        self.report_builder = StubReportBuilder()

    def predict(
        self, raw_bytes: bytes, *, request_id: str
    ) -> tuple[PredictResponse, str]:
        if self.scenario == "raise_internal":
            raise RuntimeError("Simulated internal error for API contract testing")

        upload = validate_and_reencode_upload(raw_bytes)
        quality_res = self.quality.assess_upload(upload)
        if quality_res.status == "reject":
            resp = self.report_builder.build(
                request_id=request_id,
                status="rejected_quality",
                quality=quality_res,
                localization=LocalizationResult(status="not_run"),
                referral=ReferralResult(
                    status="review", reasons=["quality_reject"], forced=True
                ),
                prediction=None,
                anatomy=AnatomyResult(status="not_run", n_valid=None, n_total=16),
                artifacts={},
                bundle_version=self.bundle_version,
            )
            return resp, upload.sha256

        loc_res, crop, _transform = self.localizer.find_disc(upload.image)
        if loc_res.status == "failed" or crop is None:
            resp = self.report_builder.build(
                request_id=request_id,
                status="completed",
                quality=quality_res,
                localization=loc_res,
                referral=ReferralResult(
                    status="review", reasons=["localization_failed"], forced=True
                ),
                prediction=None,
                anatomy=AnatomyResult(status="not_run", n_valid=None, n_total=16),
                artifacts={},
                bundle_version=self.bundle_version,
            )
            return resp, upload.sha256

        samples = self.segmenter.samples(crop, k=16)
        anat_res = self.anatomy.summarize(samples)
        logits = self.classifier.predict(crop)
        pred_res, referral_res = self.decision.decide(logits, anat_res, quality_res)

        artifacts: dict[str, str] = {}
        if anat_res.status == "available":
            artifacts["disc"] = self.artifact_store.save(
                request_id, "disc", _make_stub_png((512, 512), (40, 120, 40))
            )
            artifacts["cup"] = self.artifact_store.save(
                request_id, "cup", _make_stub_png((512, 512), (40, 60, 180))
            )
            artifacts["spread"] = self.artifact_store.save(
                request_id, "spread", _make_stub_png((512, 512), (180, 140, 30))
            )
        gradcam_bytes, _layer = self.explainer.gradcam(crop, 0)
        artifacts["gradcam"] = self.artifact_store.save(request_id, "gradcam", gradcam_bytes)

        resp = self.report_builder.build(
            request_id=request_id,
            status="completed",
            quality=quality_res,
            localization=loc_res,
            referral=referral_res,
            prediction=pred_res,
            anatomy=anat_res,
            artifacts=artifacts,
            bundle_version=self.bundle_version,
        )
        return resp, upload.sha256
