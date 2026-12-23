"""Approved D14 Pydantic v2 data contracts and bundle integrity verification.

Authoritative references:
- docs/GlaucoTrust Master Plan.md §§4, 5.2–5.4, 7
- docs/DECISIONS.md D9, D14 (approved 2026-12-22)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0.0"
CANONICAL_CLASS_ORDER: tuple[str, str, str] = ("healthy", "glaucoma", "suspect")
ALLOWED_ARTIFACT_NAMES: frozenset[str] = frozenset({"disc", "cup", "spread", "gradcam"})
REQUIRED_BUNDLE_FILES: frozenset[str] = frozenset(
    {
        "localizer.safetensors",
        "segmenter.safetensors",
        "classifier.safetensors",
        "fusion.json",
        "calibration.json",
        "policy.yaml",
    }
)
DISCLAIMER = "Research prototype; not a clinical diagnosis."

ClassLabel = Literal["healthy", "glaucoma", "suspect"]
ReferralReason = Literal[
    "low_confidence",
    "quality_review",
    "quality_reject",
    "anatomy_unavailable",
    "localization_failed",
]
DatasetId = Literal["papila", "chaksu"]
DatasetVersion = Literal["papila-v2", "chaksu-v2"]
ManifestRole = Literal[
    "classification_and_seg_eval",
    "ext_seg_train",
    "ext_seg_val",
    "ext_unannotated_excluded",
    "excluded",
]


class BundleValidationError(ValueError):
    """Raised when a model bundle fails checksum, class-order, or schema checks."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QualityScores(StrictModel):
    width_px: int = Field(ge=1)
    height_px: int = Field(ge=1)
    mean_brightness: float
    contrast_std: float | None = None
    laplacian_var: float | None = None


class QualityResult(StrictModel):
    status: Literal["pass", "review", "reject"]
    scores: QualityScores
    reasons: list[str] = Field(default_factory=list)


class LocalizationResult(StrictModel):
    status: Literal["ok", "failed", "not_run"]
    disc_box_xyxy: tuple[int, int, int, int] | None = None
    crop_box_xyxy: tuple[int, int, int, int] | None = None
    disc_area_fraction: float | None = None
    reason: str | None = None


class ReferralResult(StrictModel):
    status: Literal["auto", "review"]
    reasons: list[ReferralReason] = Field(default_factory=list)
    forced: bool = False


class PredictionResult(StrictModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    pred_class: ClassLabel = Field(alias="class")
    probabilities: dict[ClassLabel, float]
    calibrated: bool
    temperature: float | None = None
    path: Literal["fusion", "visual_only", "visual_only_fallback"]

    @model_validator(mode="after")
    def _validate_probabilities(self) -> PredictionResult:
        expected = set(CANONICAL_CLASS_ORDER)
        if set(self.probabilities.keys()) != expected:
            raise ValueError(f"probabilities keys must be exactly {CANONICAL_CLASS_ORDER}")
        total = sum(self.probabilities.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"probabilities must sum to 1.0, got {total}")
        return self


class AnatomyResult(StrictModel):
    status: Literal["available", "unavailable", "not_run"]
    vcdr_mean: float | None = None
    vcdr_std: float | None = None
    vcdr_tta_q05_q95: tuple[float, float] | None = None
    valid_rate: float | None = None
    n_valid: int | None = None
    n_total: int = 16

    @model_validator(mode="after")
    def _validate_availability_fields(self) -> AnatomyResult:
        if self.status != "available" and (
            self.vcdr_mean is not None
            or self.vcdr_std is not None
            or self.vcdr_tta_q05_q95 is not None
        ):
            raise ValueError("vCDR summary metrics must be null when anatomy is not available")
        return self


class PredictResponse(StrictModel):
    schema_version: str = SCHEMA_VERSION
    request_id: str
    status: Literal["completed", "rejected_quality"]
    quality: QualityResult
    localization: LocalizationResult
    referral: ReferralResult
    prediction: PredictionResult | None = None
    anatomy: AnatomyResult
    artifacts: dict[str, str] = Field(default_factory=dict)
    bundle_version: str
    disclaimer: str = DISCLAIMER

    @model_validator(mode="after")
    def _validate_state_matrix(self) -> PredictResponse:
        for name in self.artifacts:
            if name not in ALLOWED_ARTIFACT_NAMES:
                raise ValueError(f"Disallowed artifact name: {name!r}")

        if self.status == "rejected_quality":
            if self.quality.status != "reject":
                raise ValueError("rejected_quality requires quality.status == 'reject'")
            if self.localization.status != "not_run":
                raise ValueError("rejected_quality requires localization.status == 'not_run'")
            if self.prediction is not None:
                raise ValueError("rejected_quality requires prediction to be null")
            if self.referral.status != "review" or not self.referral.forced:
                raise ValueError("rejected_quality requires forced referral")
            if self.anatomy.status != "not_run":
                raise ValueError("rejected_quality requires anatomy.status == 'not_run'")
            if self.artifacts:
                raise ValueError("rejected_quality requires empty artifacts")
        elif self.localization.status == "failed":
            if self.prediction is not None:
                raise ValueError("localization failure requires prediction to be null")
            if self.referral.status != "review" or not self.referral.forced:
                raise ValueError("localization failure requires forced referral")
            if self.anatomy.status != "not_run":
                raise ValueError("localization failure requires anatomy.status == 'not_run'")
            if self.artifacts:
                raise ValueError("localization failure requires empty artifacts")
        else:
            if self.prediction is None:
                raise ValueError("completed response with ok localization requires prediction")
            if self.quality.status == "review" and (
                self.referral.status != "review" or not self.referral.forced
            ):
                raise ValueError("quality review requires forced referral")
            if self.anatomy.status == "unavailable" and (
                self.referral.status != "review" or not self.referral.forced
            ):
                raise ValueError("anatomy unavailable requires forced referral")
        return self


class ErrorDetail(StrictModel):
    code: Literal[
        "INVALID_IMAGE",
        "FILE_TOO_LARGE",
        "UNSUPPORTED_TYPE",
        "BAD_DIMENSIONS",
        "BUSY",
        "MODEL_UNAVAILABLE",
        "INTERNAL",
        "NOT_FOUND",
        "CSRF_FAILED",
    ]
    message: str


class ErrorResponse(StrictModel):
    request_id: str
    status: Literal["error"] = "error"
    error: ErrorDetail
    disclaimer: str = DISCLAIMER


class HealthResponse(StrictModel):
    status: Literal["ok", "unavailable"]
    bundle_loaded: bool
    checksums_verified: bool
    bundle_version: str | None = None
    reason: str | None = None


class ModelInfoResponse(StrictModel):
    bundle_version: str
    preprocess_version: str
    policy_version: str
    class_order: list[ClassLabel]
    bundle_model_path: Literal["B1", "M2"]
    is_stub: bool = False
    disclaimer: str = DISCLAIMER


class UploadLimitsConfig(StrictModel):
    max_file_bytes: int = 10 * 1024 * 1024
    allowed_mime_types: list[str] = Field(default_factory=lambda: ["image/jpeg", "image/png"])
    min_short_side_px: int = 512
    max_total_pixels: int = 25_000_000


class QualityGateConfig(StrictModel):
    reject_mean_brightness_min: float = 10.0
    reject_mean_brightness_max: float = 245.0
    review_bounds_source: Literal["run_train_fundus_mask_p01_p99"] = (
        "run_train_fundus_mask_p01_p99"
    )
    laplacian_var_p01: float | None = None
    laplacian_var_p99: float | None = None
    brightness_p01: float | None = None
    brightness_p99: float | None = None
    contrast_p01: float | None = None
    contrast_p99: float | None = None


class LocalizationConfig(StrictModel):
    min_disc_area_fraction: float = 0.001
    crop_scale: float = 3.0


class AnatomyConfig(StrictModel):
    tta_k: int = 16
    outside_cup_max_fraction: float = 0.05
    min_valid_rate: float = 0.80


class ReferralConfig(StrictModel):
    target_coverage: float = 0.80
    fusion_max_prob_threshold: float | None = None
    visual_only_max_prob_threshold: float | None = None
    forced_referral_conditions: list[ReferralReason] = Field(
        default_factory=lambda: [
            "quality_review",
            "quality_reject",
            "anatomy_unavailable",
            "localization_failed",
        ]
    )


class PolicyConfig(StrictModel):
    policy_version: str
    bundle_model_path: Literal["B1", "M2"]
    class_order: list[ClassLabel]
    upload_limits: UploadLimitsConfig = Field(default_factory=UploadLimitsConfig)
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    localization: LocalizationConfig = Field(default_factory=LocalizationConfig)
    anatomy: AnatomyConfig = Field(default_factory=AnatomyConfig)
    referral: ReferralConfig = Field(default_factory=ReferralConfig)

    @model_validator(mode="after")
    def _validate_class_order(self) -> PolicyConfig:
        if tuple(self.class_order) != CANONICAL_CLASS_ORDER:
            raise ValueError(
                f"class_order must be {list(CANONICAL_CLASS_ORDER)}, got {self.class_order}"
            )
        return self


class BundleManifest(StrictModel):
    bundle_version: str
    preprocess_version: str
    commit: str
    data_hash: str
    fold_hash: str
    class_order: list[ClassLabel]
    checksums: dict[str, str]

    @model_validator(mode="after")
    def _validate_class_order(self) -> BundleManifest:
        if tuple(self.class_order) != CANONICAL_CLASS_ORDER:
            raise ValueError(
                f"manifest class_order must be {list(CANONICAL_CLASS_ORDER)}, got {self.class_order}"
            )
        return self


class ManifestRow(StrictModel):
    """Master Plan §4 19-column manifest row validated against approved D14 enums."""

    image_id: str
    dataset_id: DatasetId
    dataset_version: DatasetVersion
    patient_id: str
    eye: Literal["OD", "OS", ""] = ""
    label_raw: Literal["0", "1", "2", ""] = ""
    label_mapped: Literal["healthy", "glaucoma", "suspect", ""] = ""
    image_path: str
    sha256: str
    phash: str = ""
    disc_mask_exp1: str = ""
    cup_mask_exp1: str = ""
    disc_mask_exp2: str = ""
    cup_mask_exp2: str = ""
    role: ManifestRole
    outer_fold_s11: int | None = Field(default=None, ge=0, le=4)
    outer_fold_s22: int | None = Field(default=None, ge=0, le=4)
    outer_fold_s33: int | None = Field(default=None, ge=0, le=4)
    exclude_reason: str = ""

    @model_validator(mode="after")
    def _validate_consistency(self) -> ManifestRow:
        code_to_label = {"0": "healthy", "1": "glaucoma", "2": "suspect"}
        if self.label_raw and self.label_mapped != code_to_label[self.label_raw]:
            raise ValueError(
                f"label_raw={self.label_raw} requires label_mapped={code_to_label[self.label_raw]!r}"
            )
        if not self.label_raw and self.label_mapped:
            raise ValueError("label_mapped cannot be set when label_raw is empty")
        if self.dataset_id == "papila" and self.dataset_version != "papila-v2":
            raise ValueError("dataset_id='papila' requires dataset_version='papila-v2'")
        if self.dataset_id == "chaksu" and self.dataset_version != "chaksu-v2":
            raise ValueError("dataset_id='chaksu' requires dataset_version='chaksu-v2'")
        if self.role == "excluded" and not self.exclude_reason:
            raise ValueError("role='excluded' requires a non-empty exclude_reason")
        if self.role != "classification_and_seg_eval" and any(
            f is not None for f in (self.outer_fold_s11, self.outer_fold_s22, self.outer_fold_s33)
        ):
            raise ValueError("outer folds are only valid for role='classification_and_seg_eval'")
        return self


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_bundle_manifest(bundle_dir: Path) -> tuple[BundleManifest, PolicyConfig]:
    """Verify bundle manifest.json, all listed SHA-256 checksums, and policy class_order."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise BundleValidationError(f"Missing bundle manifest: {manifest_path}")
    try:
        raw_manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = BundleManifest.model_validate(raw_manifest)
    except Exception as exc:
        raise BundleValidationError(f"Invalid bundle manifest: {exc}") from exc

    missing_required = sorted(REQUIRED_BUNDLE_FILES - set(manifest.checksums.keys()))
    if missing_required:
        raise BundleValidationError(
            f"Missing required §7 bundle file(s) in manifest checksums: {missing_required}"
        )

    for rel_name, expected_sha in manifest.checksums.items():
        if Path(rel_name).is_absolute() or ".." in Path(rel_name).parts:
            raise BundleValidationError(f"Unsafe bundle file path: {rel_name!r}")
        target = bundle_dir / rel_name
        if not target.is_file():
            raise BundleValidationError(f"Missing bundle file: {rel_name}")
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha.strip().upper():
            raise BundleValidationError(
                f"Checksum mismatch for {rel_name}: expected {expected_sha.upper()}, got {actual_sha}"
            )

    policy_path = bundle_dir / "policy.yaml"
    if not policy_path.is_file():
        raise BundleValidationError("Missing policy.yaml in model bundle")
    if "policy.yaml" not in manifest.checksums:
        raise BundleValidationError("policy.yaml checksum missing from manifest.json")
    try:
        raw_policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        policy = PolicyConfig.model_validate(raw_policy)
    except Exception as exc:
        raise BundleValidationError(f"Invalid policy.yaml: {exc}") from exc

    if policy.class_order != manifest.class_order:
        raise BundleValidationError("policy.yaml class_order does not match manifest.json")
    return manifest, policy
