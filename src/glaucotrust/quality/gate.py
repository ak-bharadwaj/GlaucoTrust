"""Image quality gate implementing Master Plan §5.4, D9, and D14.

Pure NumPy + Pillow (zero OpenCV dependency) so CI tests stay lightweight.
- Reject: shorter side < 512 px, or mean brightness < 10 or > 245.
- Review: Laplacian variance, brightness, or contrast outside the 1st-99th
  percentile of that run's training images, measured inside the fundus mask.
  Review never drops eyes from evaluation metrics.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.contracts.schemas import QualityGateConfig, QualityResult, QualityScores
from glaucotrust.preprocessing.geometry import largest_connected_component


def estimate_fundus_mask(rgb: np.ndarray, *, threshold: int = 10) -> np.ndarray:
    """Estimate binary uint8 (0/1) fundus mask excluding black background border."""
    max_ch = rgb.max(axis=2)
    raw = (max_ch > threshold).astype(np.uint8)
    lcc = largest_connected_component(raw)
    if int(lcc.sum()) == 0:
        return np.ones(max_ch.shape, dtype=np.uint8)
    return lcc


def compute_quality_metrics(img: Image.Image) -> tuple[QualityScores, np.ndarray]:
    """Compute width, height, mean brightness, masked contrast std, and Laplacian variance."""
    rgb_img = img.convert("RGB")
    w, h = rgb_img.size
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    gray = np.asarray(rgb_img.convert("L"), dtype=np.float32)

    mean_brightness_all = float(gray.mean())
    mask = estimate_fundus_mask(rgb)
    inside = mask > 0
    contrast_std = float(gray[inside].std()) if inside.any() else float(gray.std())

    # 4-neighbour discrete Laplacian computed strictly on valid interior pixels
    if h >= 3 and w >= 3:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        m_int = inside[1:-1, 1:-1]
        laplacian_var = float(lap[m_int].var()) if m_int.any() else float(lap.var())
    else:
        laplacian_var = 0.0

    scores = QualityScores(
        width_px=w,
        height_px=h,
        mean_brightness=round(mean_brightness_all, 4),
        contrast_std=round(contrast_std, 4),
        laplacian_var=round(laplacian_var, 4),
    )
    return scores, mask


def fit_review_bounds(images: Iterable[Image.Image]) -> dict[str, float]:
    """Compute p01-p99 review bounds inside fundus mask from a run's training images (D14)."""
    b_vals: list[float] = []
    c_vals: list[float] = []
    l_vals: list[float] = []
    for im in images:
        scores, _ = compute_quality_metrics(im)
        b_vals.append(scores.mean_brightness)
        c_vals.append(float(scores.contrast_std or 0.0))
        l_vals.append(float(scores.laplacian_var or 0.0))
    if not b_vals:
        raise ValueError("Cannot fit quality review bounds on empty image iterable.")
    return {
        "brightness_p01": float(np.percentile(b_vals, 1)),
        "brightness_p99": float(np.percentile(b_vals, 99)),
        "contrast_p01": float(np.percentile(c_vals, 1)),
        "contrast_p99": float(np.percentile(c_vals, 99)),
        "laplacian_var_p01": float(np.percentile(l_vals, 1)),
        "laplacian_var_p99": float(np.percentile(l_vals, 99)),
    }


class FundusQualityService:
    """Master Plan §7 QualityService implementation backed by QualityGateConfig."""

    def __init__(
        self,
        config: QualityGateConfig | None = None,
        *,
        min_short_side_px: int = 512,
    ) -> None:
        self.config = config or QualityGateConfig()
        self.min_short_side_px = min_short_side_px

    def assess(self, img: Image.Image) -> QualityResult:
        scores, _ = compute_quality_metrics(img)
        reject_reasons: list[str] = []
        if min(scores.width_px, scores.height_px) < self.min_short_side_px:
            reject_reasons.append("short_side_below_512")
        if scores.mean_brightness < self.config.reject_mean_brightness_min:
            reject_reasons.append("mean_brightness_too_low")
        if scores.mean_brightness > self.config.reject_mean_brightness_max:
            reject_reasons.append("mean_brightness_too_high")
        if reject_reasons:
            return QualityResult(status="reject", scores=scores, reasons=reject_reasons)

        review_reasons: list[str] = []
        cfg = self.config
        if cfg.brightness_p01 is not None and scores.mean_brightness < cfg.brightness_p01:
            review_reasons.append("brightness_below_p01")
        if cfg.brightness_p99 is not None and scores.mean_brightness > cfg.brightness_p99:
            review_reasons.append("brightness_above_p99")
        if cfg.contrast_p01 is not None and (scores.contrast_std or 0.0) < cfg.contrast_p01:
            review_reasons.append("contrast_below_p01")
        if cfg.contrast_p99 is not None and (scores.contrast_std or 0.0) > cfg.contrast_p99:
            review_reasons.append("contrast_above_p99")
        if cfg.laplacian_var_p01 is not None and (scores.laplacian_var or 0.0) < cfg.laplacian_var_p01:
            review_reasons.append("laplacian_var_below_p01")
        if cfg.laplacian_var_p99 is not None and (scores.laplacian_var or 0.0) > cfg.laplacian_var_p99:
            review_reasons.append("laplacian_var_above_p99")

        status: Any = "review" if review_reasons else "pass"
        return QualityResult(status=status, scores=scores, reasons=review_reasons)
