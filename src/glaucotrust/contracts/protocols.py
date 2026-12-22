"""Master Plan §7 module contract protocols (WP1 wiring interfaces only)."""

from __future__ import annotations

from typing import Any, Protocol

from PIL import Image

from glaucotrust.contracts.schemas import (
    AnatomyResult,
    LocalizationResult,
    PredictionResult,
    PredictResponse,
    QualityResult,
    ReferralResult,
)


class QualityService(Protocol):
    """QualityService.assess(img) -> status, scores, reasons"""

    def assess(self, img: Image.Image) -> QualityResult: ...


class Localizer(Protocol):
    """Localizer.find_disc(img) -> ok, box, transform"""

    def find_disc(self, img: Image.Image) -> tuple[LocalizationResult, Image.Image | None, dict[str, Any]]: ...


class Segmenter(Protocol):
    """Segmenter.samples(crop, k=16) -> mask pairs in original coordinates"""

    def samples(self, crop: Image.Image, k: int = 16) -> list[tuple[Any, Any]]: ...


class Anatomy(Protocol):
    """Anatomy.summarize(samples) -> status, features"""

    def summarize(self, samples: list[tuple[Any, Any]]) -> AnatomyResult: ...


class Classifier(Protocol):
    """Classifier.predict(crop) -> logits"""

    def predict(self, crop: Image.Image) -> tuple[float, float, float]: ...


class DecisionService(Protocol):
    """DecisionService.decide(vis, anat, q) -> path, probabilities, review, reasons"""

    def decide(
        self,
        visual_logits: tuple[float, float, float],
        anatomy: AnatomyResult,
        quality: QualityResult,
    ) -> tuple[PredictionResult, ReferralResult]: ...


class Explainer(Protocol):
    """Explainer.gradcam(crop, class_id) -> heatmap, layer"""

    def gradcam(self, crop: Image.Image, class_id: int) -> tuple[Any, str]: ...


class ReportBuilder(Protocol):
    """ReportBuilder.build(...) -> schema-validated response"""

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
    ) -> PredictResponse: ...


class InferenceService(Protocol):
    """Top-level orchestration called by Flask API (Master Plan §5)."""

    def predict(self, raw_bytes: bytes, *, request_id: str) -> PredictResponse: ...
