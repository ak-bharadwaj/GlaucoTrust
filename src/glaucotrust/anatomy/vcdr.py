"""WP6 vCDR extraction, validity checks, TTA aggregation & overlay rendering (§5.2, D11 §C, D12).

Pure NumPy + Pillow (no torch/OpenCV required) so CI runs all geometry tests cleanly.
Key D12 invariants:
- Population standard deviation (ddof=0).
- Linear quantile interpolation for q05 and q95 (np.quantile(..., method="linear")).
- Inclusive vertical extent (y_max - y_min + 1).
- Available iff valid_rate >= 0.80 (n_valid >= 13 of 16); else anatomy summary is null (never 0).
- q05-q95 is a TTA perturbation spread, NOT a statistical confidence interval.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.contracts.schemas import AnatomyResult
from glaucotrust.preprocessing.geometry import largest_connected_component

OUTSIDE_CUP_MAX_FRACTION = 0.05
MIN_VALID_RATE = 0.80


def compute_sample_vcdr(
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
    *,
    crop_box_xyxy: tuple[int, int, int, int] | None = None,
    outside_max_frac: float = OUTSIDE_CUP_MAX_FRACTION,
) -> dict[str, Any]:
    """Compute validity checks and inclusive vertical extent vCDR on one mask pair."""
    disc = largest_connected_component(disc_mask)
    cup = largest_connected_component(cup_mask)
    d_area = int(disc.sum())
    c_area = int(cup.sum())
    if d_area == 0 or c_area == 0:
        return {
            "valid": False,
            "reason": "empty_disc" if d_area == 0 else "empty_cup",
            "outside_frac": None,
            "vcdr": None,
            "disc_empty": d_area == 0,
            "cup_empty": c_area == 0,
        }

    outside_frac = float(((cup > 0) & ~(disc > 0)).sum() / float(c_area))
    touches_border = False
    if crop_box_xyxy is not None:
        cx0, cy0, cx1, cy1 = crop_box_xyxy
        ys_d, xs_d = np.nonzero(disc > 0)
        touches_border = bool(
            int(xs_d.min()) <= cx0
            or int(xs_d.max()) >= cx1 - 1
            or int(ys_d.min()) <= cy0
            or int(ys_d.max()) >= cy1 - 1
        )
    else:
        h, w = disc.shape
        ys_d, xs_d = np.nonzero(disc > 0)
        touches_border = bool(
            int(xs_d.min()) <= 0
            or int(xs_d.max()) >= w - 1
            or int(ys_d.min()) <= 0
            or int(ys_d.max()) >= h - 1
        )

    if outside_frac > outside_max_frac:
        return {
            "valid": False,
            "reason": "cup_outside_disc_gt_0_05",
            "outside_frac": round(outside_frac, 6),
            "vcdr": None,
            "disc_empty": False,
            "cup_empty": False,
        }
    if touches_border:
        return {
            "valid": False,
            "reason": "disc_touches_crop_border",
            "outside_frac": round(outside_frac, 6),
            "vcdr": None,
            "disc_empty": False,
            "cup_empty": False,
        }

    cup_clipped = (cup > 0) & (disc > 0)
    if int(cup_clipped.sum()) == 0:
        return {
            "valid": False,
            "reason": "empty_cup_after_clip",
            "outside_frac": round(outside_frac, 6),
            "vcdr": None,
            "disc_empty": False,
            "cup_empty": True,
        }

    ys_d = np.nonzero(disc > 0)[0]
    ys_c = np.nonzero(cup_clipped)[0]
    d_h = int(ys_d.max()) - int(ys_d.min()) + 1
    c_h = int(ys_c.max()) - int(ys_c.min()) + 1
    return {
        "valid": True,
        "reason": "",
        "outside_frac": round(outside_frac, 6),
        "vcdr": float(c_h) / float(d_h),
        "disc_empty": False,
        "cup_empty": False,
    }


def summarize_tta_samples(
    samples: list[tuple[np.ndarray, np.ndarray]],
    *,
    crop_box_xyxy: tuple[int, int, int, int] | None = None,
    outside_max_frac: float = OUTSIDE_CUP_MAX_FRACTION,
    min_valid_rate: float = MIN_VALID_RATE,
) -> tuple[AnatomyResult, dict[str, Any]]:
    """Aggregate K TTA (disc, cup) mask pairs per Master Plan §5.2 & D12."""
    n_total = len(samples)
    if n_total == 0:
        return (
            AnatomyResult(
                status="unavailable",
                vcdr_mean=None,
                vcdr_std=None,
                vcdr_tta_q05_q95=None,
                valid_rate=0.0,
                n_valid=0,
                n_total=0,
            ),
            {"per_sample": [], "valid_vcdrs": [], "invalid_reasons": {}},
        )

    valid_vcdrs: list[float] = []
    per_sample: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    for d_mask, c_mask in samples:
        res = compute_sample_vcdr(
            d_mask,
            c_mask,
            crop_box_xyxy=crop_box_xyxy,
            outside_max_frac=outside_max_frac,
        )
        per_sample.append(res)
        if res["valid"] and res["vcdr"] is not None:
            valid_vcdrs.append(float(res["vcdr"]))
        else:
            r = str(res["reason"])
            reasons[r] = reasons.get(r, 0) + 1

    n_valid = len(valid_vcdrs)
    valid_rate = n_valid / float(n_total)
    available = valid_rate >= min_valid_rate and n_valid > 0
    if not available:
        return (
            AnatomyResult(
                status="unavailable",
                vcdr_mean=None,
                vcdr_std=None,
                vcdr_tta_q05_q95=None,
                valid_rate=round(valid_rate, 6),
                n_valid=n_valid,
                n_total=n_total,
            ),
            {"per_sample": per_sample, "valid_vcdrs": valid_vcdrs, "invalid_reasons": reasons},
        )

    arr = np.asarray(valid_vcdrs, dtype=np.float64)
    v_mean = float(arr.mean())
    v_std = float(arr.std(ddof=0))  # D12: population std
    q05 = float(np.quantile(arr, 0.05, method="linear"))  # D12: linear quantiles
    q95 = float(np.quantile(arr, 0.95, method="linear"))
    return (
        AnatomyResult(
            status="available",
            vcdr_mean=round(v_mean, 6),
            vcdr_std=round(v_std, 6),
            vcdr_tta_q05_q95=(round(q05, 6), round(q95, 6)),
            valid_rate=round(valid_rate, 6),
            n_valid=n_valid,
            n_total=n_total,
        ),
        {"per_sample": per_sample, "valid_vcdrs": valid_vcdrs, "invalid_reasons": reasons},
    )


class RealAnatomyService:
    """Master Plan §7 Anatomy protocol backed by summarize_tta_samples."""

    def __init__(
        self,
        *,
        outside_max_frac: float = OUTSIDE_CUP_MAX_FRACTION,
        min_valid_rate: float = MIN_VALID_RATE,
    ) -> None:
        self.outside_max_frac = outside_max_frac
        self.min_valid_rate = min_valid_rate

    def summarize(
        self,
        samples: list[tuple[Any, Any]],
        *,
        crop_box_xyxy: tuple[int, int, int, int] | None = None,
    ) -> AnatomyResult:
        res, _ = summarize_tta_samples(
            samples,
            crop_box_xyxy=crop_box_xyxy,
            outside_max_frac=self.outside_max_frac,
            min_valid_rate=self.min_valid_rate,
        )
        return res


def render_mask_overlay_png(
    base_rgb: Image.Image,
    mask_2d: np.ndarray,
    *,
    color_rgb: tuple[int, int, int] = (0, 220, 120),
    alpha: float = 0.45,
) -> bytes:
    """Render semi-transparent binary mask overlay PNG (lossless, zero EXIF)."""
    img = np.asarray(base_rgb.convert("RGB"), dtype=np.float32)
    m = (mask_2d > 0)
    if m.shape != img.shape[:2]:
        m_im = Image.fromarray((m.astype(np.uint8) * 255), mode="L").resize(
            (img.shape[1], img.shape[0]),
            resample=Image.Resampling.NEAREST,
        )
        m = np.asarray(m_im, dtype=np.uint8) > 0
    col = np.array(color_rgb, dtype=np.float32)
    out = img.copy()
    out[m] = (1.0 - alpha) * out[m] + alpha * col
    buf = io.BytesIO()
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def render_tta_spread_png(
    base_rgb: Image.Image,
    masks: list[np.ndarray],
) -> bytes:
    """Render TTA disagreement/spread heatmap (Bernoulli std across K masks) overlaid on crop."""
    img = np.asarray(base_rgb.convert("RGB"), dtype=np.float32)
    h, w = img.shape[:2]
    stack = []
    for m in masks:
        mm = (m > 0).astype(np.uint8)
        if mm.shape != (h, w):
            mm = (
                np.asarray(
                    Image.fromarray(mm * 255, mode="L").resize((w, h), resample=Image.Resampling.NEAREST),
                    dtype=np.uint8,
                )
                > 0
            ).astype(np.uint8)
        stack.append(mm)
    arr = np.stack(stack, axis=0).astype(np.float32)
    p = arr.mean(axis=0)
    # 0 at unanimous, 1.0 at p=0.5 max disagreement
    spread = np.clip(4.0 * p * (1.0 - p), 0.0, 1.0)
    heat = np.zeros_like(img)
    heat[:, :, 0] = 255.0 * spread
    heat[:, :, 1] = 200.0 * spread * (1.0 - 0.4 * spread)
    heat[:, :, 2] = 30.0 * spread
    alpha = (0.75 * spread)[:, :, None]
    out = (1.0 - alpha) * img + alpha * heat
    buf = io.BytesIO()
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()
