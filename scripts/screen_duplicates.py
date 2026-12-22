"""Automated fundus vessel-feature duplicate screening (NOT human review).

Uses SIFT keypoints on the CLAHE-enhanced green channel strictly inside an eroded
fundus interior mask (excluding black borders and circular aperture rims), followed
by Lowe's ratio test and RANSAC similarity (partial affine, 4-DOF) verification.

This is an automated screening aid approved as a deviation from Master Plan §4
human visual review of all pHash <= 6 pairs (see docs/DECISIONS.md). It MUST NOT
be recorded as human review, and it NEVER excludes or merges any image. Any pair
scoring above the control-calibrated threshold requires PENDING human review.

Two-stage workflow (enforces validating controls BEFORE inspecting candidates):
  1. --mode validate : runs positive & negative controls only, verifies clear
                       separation, fixes threshold from controls only, and
                       saves duplicate_screen_calibration.json.
  2. --mode screen   : requires a passing calibration JSON, scores all candidate
                       pairs, writes duplicate_screen_results.json, and writes a
                       local gitignored HTML review page for flagged pairs only.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

WORK_WIDTH = 1024
MASK_THRESHOLD = 15
MASK_ERODE_FRAC = 0.045  # Erode ~4.5% of shorter side inward from black border/rim.
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID = (8, 8)
SIFT_NFEATURES = 3000
SIFT_CONTRAST_THRESHOLD = 0.01
MIN_KEYPOINTS_PER_IMAGE = 50
LOWE_RATIO = 0.75
RANSAC_REPROJ_THRESHOLD = 5.0
RANSAC_MAX_ITERS = 2000
RANSAC_CONFIDENCE = 0.995

CONTROL_SEED = 42
N_POSITIVE_IMAGES = 25
N_NEGATIVE_SAME_LAT = 100
N_NEGATIVE_ANY_LAT = 100
MIN_SEPARATION_GAP = 10  # Require clear gap (min_pos - max_neg >= 10 inliers).


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python-headless is required to run SIFT/RANSAC screening "
            "(declared under pyproject.toml [project.optional-dependencies].ml)."
        ) from exc
    return cv2


def compute_threshold_from_controls(
    pos_scores: list[int],
    neg_scores: list[int],
    *,
    min_gap: int = MIN_SEPARATION_GAP,
) -> dict[str, Any]:
    """Compute a locked inlier threshold strictly from positive & negative controls.

    Uses a conservative low-false-negative rule when controls separate cleanly:
      threshold = max_neg + max(3, floor(0.25 * (min_pos - max_neg)))
    (capped strictly below min_pos). Fails if min_pos - max_neg < min_gap.
    """
    if not pos_scores or not neg_scores:
        raise ValueError("Both positive and negative control score lists must be non-empty.")
    min_pos = min(pos_scores)
    max_neg = max(neg_scores)
    gap = min_pos - max_neg
    separated = gap >= min_gap
    result: dict[str, Any] = {
        "separated": separated,
        "min_gap_required": min_gap,
        "actual_gap": gap,
        "pos_count": len(pos_scores),
        "neg_count": len(neg_scores),
        "pos_min": min_pos,
        "pos_median": float(np.median(pos_scores)),
        "pos_max": max(pos_scores),
        "neg_min": min(neg_scores),
        "neg_median": float(np.median(neg_scores)),
        "neg_p95": float(np.percentile(neg_scores, 95)),
        "neg_max": max_neg,
        "threshold_inliers": None,
        "rule": "max_neg + max(3, floor(0.25 * (min_pos - max_neg)))",
    }
    if separated:
        offset = max(3, math.floor(0.25 * gap))
        threshold = max_neg + offset
        if threshold >= min_pos:
            threshold = max_neg + 1
        result["threshold_inliers"] = int(threshold)
        result["pos_above_threshold"] = sum(1 for s in pos_scores if s > threshold)
        result["neg_above_threshold"] = sum(1 for s in neg_scores if s > threshold)
    return result


def build_fundus_interior_mask(rgb: np.ndarray, cv2: Any) -> np.ndarray:
    """Return eroded uint8 mask (0/255) strictly inside the circular fundus."""
    h, w = rgb.shape[:2]
    max_ch = rgb.max(axis=2)
    raw = (max_ch > MASK_THRESHOLD).astype(np.uint8) * 255

    # Clean tiny specks and keep largest connected component (the fundus aperture).
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_small)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_small)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return np.zeros((h, w), dtype=np.uint8)
    largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest = (labels == largest_idx).astype(np.uint8) * 255

    # Fill internal holes (e.g., very dark central regions) via flood fill from border.
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = largest
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), dtype=np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(flood[1:-1, 1:-1])
    filled = cv2.bitwise_or(largest, holes)

    # Erode inward so circular border rim, glare arcs, and black edge are ignored.
    radius = max(5, int(round(min(h, w) * MASK_ERODE_FRAC)))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    eroded = cv2.erode(filled, k_erode, iterations=1)
    return eroded


def preprocess_green_clahe(rgb: np.ndarray, cv2: Any) -> tuple[np.ndarray, np.ndarray]:
    """Downscale RGB to WORK_WIDTH, build interior mask, and apply CLAHE on green channel."""
    h, w = rgb.shape[:2]
    if w != WORK_WIDTH:
        scale = WORK_WIDTH / float(w)
        new_h = max(1, int(round(h * scale)))
        rgb_work = cv2.resize(rgb, (WORK_WIDTH, new_h), interpolation=cv2.INTER_AREA)
    else:
        rgb_work = rgb

    mask = build_fundus_interior_mask(rgb_work, cv2)
    green = rgb_work[:, :, 1].copy()

    # Normalize interior contrast (p1-p99 stretch inside mask) and fill outside with median
    # before CLAHE so dark images retain vessel keypoints and border tiles do not spike.
    inside_vals = green[mask > 0].astype(np.float32)
    if inside_vals.size > 0:
        lo, hi = np.percentile(inside_vals, [1.0, 99.0])
        if hi > lo + 1.0:
            green_f = np.clip((green.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0) * 255.0
            green_norm = green_f.astype(np.uint8)
        else:
            green_norm = green
        fill_val = int(np.median(green_norm[mask > 0]))
        green_padded = np.where(mask > 0, green_norm, fill_val).astype(np.uint8)
    else:
        green_padded = green

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    clahe_g = clahe.apply(green_padded)
    return clahe_g, mask


def extract_features(
    rgb: np.ndarray,
    cv2: Any,
    sift: Any,
) -> tuple[np.ndarray, np.ndarray, list[Any], np.ndarray | None]:
    clahe_g, mask = preprocess_green_clahe(rgb, cv2)
    kps, desc = sift.detectAndCompute(clahe_g, mask)
    return clahe_g, mask, list(kps), desc


def match_pair(
    kps_a: list[Any],
    desc_a: np.ndarray | None,
    kps_b: list[Any],
    desc_b: np.ndarray | None,
    cv2: Any,
) -> dict[str, Any]:
    """Match SIFT descriptors with Lowe's ratio test + RANSAC partial affine (4-DOF)."""
    if desc_a is None or desc_b is None or len(kps_a) < 4 or len(kps_b) < 4:
        return {
            "n_kp_a": len(kps_a),
            "n_kp_b": len(kps_b),
            "n_good_matches": 0,
            "n_inliers": 0,
            "inlier_ratio": 0.0,
            "scale": None,
            "rotation_deg": None,
            "inlier_matches": [],
        }

    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_knn = bf.knnMatch(desc_a, desc_b, k=2)

    # Lowe's ratio test + keep best unique trainIdx match (prevents many-to-one inflation).
    best_by_train: dict[int, Any] = {}
    for pair in raw_knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < LOWE_RATIO * n.distance:
            prev = best_by_train.get(m.trainIdx)
            if prev is None or m.distance < prev.distance:
                best_by_train[m.trainIdx] = m

    good = list(best_by_train.values())
    if len(good) < 4:
        return {
            "n_kp_a": len(kps_a),
            "n_kp_b": len(kps_b),
            "n_good_matches": len(good),
            "n_inliers": 0,
            "inlier_ratio": 0.0,
            "scale": None,
            "rotation_deg": None,
            "inlier_matches": [],
        }

    pts_a = np.float32([kps_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kps_b[m.trainIdx].pt for m in good])
    mat, inliers = cv2.estimateAffinePartial2D(
        pts_a,
        pts_b,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_REPROJ_THRESHOLD,
        maxIters=RANSAC_MAX_ITERS,
        confidence=RANSAC_CONFIDENCE,
    )
    if mat is None or inliers is None:
        return {
            "n_kp_a": len(kps_a),
            "n_kp_b": len(kps_b),
            "n_good_matches": len(good),
            "n_inliers": 0,
            "inlier_ratio": 0.0,
            "scale": None,
            "rotation_deg": None,
            "inlier_matches": [],
        }

    inlier_mask = inliers.ravel().astype(bool)
    inlier_matches = [m for m, ok in zip(good, inlier_mask, strict=True) if ok]
    n_inliers = len(inlier_matches)
    scale = float(math.hypot(mat[0, 0], mat[1, 0]))
    rot_deg = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
    return {
        "n_kp_a": len(kps_a),
        "n_kp_b": len(kps_b),
        "n_good_matches": len(good),
        "n_inliers": n_inliers,
        "inlier_ratio": round(n_inliers / float(len(good)), 4),
        "scale": round(scale, 4),
        "rotation_deg": round(rot_deg, 2),
        "inlier_matches": inlier_matches,
    }


def _strip_matches(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "inlier_matches"}


def make_positive_variants(rgb: np.ndarray, cv2: Any) -> dict[str, np.ndarray]:
    """Generate realistic transformed copies of the same fundus image."""
    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    variants: dict[str, np.ndarray] = {}

    # 1. Rotated +15 degrees (black border)
    m_rot15 = cv2.getRotationMatrix2D(center, 15.0, 1.0)
    variants["rotated_15deg"] = cv2.warpAffine(
        rgb, m_rot15, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )

    # 2. Rotated +90 degrees (tests full rotation invariance)
    m_rot90 = cv2.getRotationMatrix2D(center, 90.0, 1.0)
    variants["rotated_90deg"] = cv2.warpAffine(
        rgb, m_rot90, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )

    # 3. Shifted (+4% W, -4% H)
    dx = round(0.04 * w)
    dy = round(-0.04 * h)
    m_shift = np.float32([[1, 0, dx], [0, 1, dy]])
    variants["shifted_4pct"] = cv2.warpAffine(
        rgb, m_shift, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )

    # 4. Cropped 15% inward on all sides and resized back (FOV zoom/crop change)
    cx0, cx1 = round(0.15 * w), round(0.85 * w)
    cy0, cy1 = round(0.15 * h), round(0.85 * h)
    cropped = rgb[cy0:cy1, cx0:cx1]
    variants["cropped_15pct"] = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Brightness + contrast + gamma shift
    norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    bright = np.clip((norm**0.75) * 0.85 + 0.08, 0.0, 1.0)
    variants["brightness_gamma"] = (bright * 255.0).astype(np.uint8)

    # 6. Combined: rotate +10 deg, shift, crop 10%, darken/gamma, JPEG q=70 re-save
    m_comb = cv2.getRotationMatrix2D(center, -10.0, 1.0)
    m_comb[0, 2] += 0.025 * w
    m_comb[1, 2] += 0.02 * h
    comb = cv2.warpAffine(rgb, m_comb, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    comb = comb[round(0.10 * h) : round(0.90 * h), round(0.10 * w) : round(0.90 * w)]
    comb = cv2.resize(comb, (w, h), interpolation=cv2.INTER_LINEAR)
    comb_f = np.clip(comb.astype(np.float32) / 255.0, 0.0, 1.0)
    comb = (np.clip((comb_f**1.3) * 0.9, 0.0, 1.0) * 255.0).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(comb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if not ok:
        raise RuntimeError("Failed JPEG re-encode in positive control generator.")
    variants["combined_jpeg_q70"] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    return variants


def load_manifest_rows(manifest_path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["image_id"]] = row
    return rows


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def summarize_scores(scores: list[int]) -> dict[str, Any]:
    if not scores:
        return {}
    return {
        "count": len(scores),
        "min": int(min(scores)),
        "p50": float(np.percentile(scores, 50)),
        "p90": float(np.percentile(scores, 90)),
        "p95": float(np.percentile(scores, 95)),
        "p99": float(np.percentile(scores, 99)),
        "max": int(max(scores)),
        "mean": round(float(np.mean(scores)), 3),
        "histogram": {str(k): int(v) for k, v in sorted(Counter(scores).items())},
    }


def run_validate(
    *,
    repo_root: Path,
    manifest_path: Path,
    candidates_path: Path,
    calibration_out: Path,
) -> int:
    """Validate on independent positive & negative controls only (never inspects candidate scores)."""
    cv2 = _import_cv2()
    sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES, contrastThreshold=SIFT_CONTRAST_THRESHOLD)
    rows = load_manifest_rows(manifest_path)

    # Read ONLY candidate ID pairs to guarantee negative controls exclude them.
    cand_data = json.loads(candidates_path.read_text(encoding="utf-8"))
    cand_pair_set = {
        tuple(sorted((p["image_id_a"], p["image_id_b"]))) for p in cand_data["pairs"]
    }

    rng = random.Random(CONTROL_SEED)
    by_patient: dict[str, list[str]] = {}
    for iid, row in sorted(rows.items()):
        by_patient.setdefault(row["patient_id"], []).append(iid)
    all_patients = sorted(by_patient.keys())

    # Positive controls: N_POSITIVE_IMAGES distinct patients (alternating OD/OS).
    pos_patients = rng.sample(all_patients, N_POSITIVE_IMAGES)
    pos_image_ids = [
        sorted(by_patient[pid])[idx % len(by_patient[pid])]
        for idx, pid in enumerate(pos_patients)
    ]

    pos_records: list[dict[str, Any]] = []
    pos_by_variant: dict[str, list[int]] = {}
    mask_fracs: list[float] = []
    for iid in pos_image_ids:
        rgb = load_rgb(repo_root / rows[iid]["image_path"])
        _, mask_a, kps_a, desc_a = extract_features(rgb, cv2, sift)
        mask_fracs.append(float((mask_a > 0).mean()))
        for vname, v_rgb in make_positive_variants(rgb, cv2).items():
            _, _, kps_b, desc_b = extract_features(v_rgb, cv2, sift)
            res = match_pair(kps_a, desc_a, kps_b, desc_b, cv2)
            pos_records.append(
                {
                    "image_id": iid,
                    "variant": vname,
                    **_strip_matches(res),
                }
            )
            pos_by_variant.setdefault(vname, []).append(res["n_inliers"])

    # Negative controls: strictly different-patient pairs NOT in duplicate_candidates.json.
    od_ids = sorted(iid for iid, r in rows.items() if r["eye"] == "OD")
    os_ids = sorted(iid for iid, r in rows.items() if r["eye"] == "OS")
    all_ids = sorted(rows.keys())

    def _sample_neg_pairs(pool_a: list[str], pool_b: list[str], target: int, seen: set[tuple[str, str]]) -> list[tuple[str, str]]:
        chosen: list[tuple[str, str]] = []
        attempts = 0
        while len(chosen) < target and attempts < target * 50:
            attempts += 1
            a = rng.choice(pool_a)
            b = rng.choice(pool_b)
            if rows[a]["patient_id"] == rows[b]["patient_id"]:
                continue
            key = tuple(sorted((a, b)))
            if key in cand_pair_set or key in seen:
                continue
            seen.add(key)
            chosen.append(key)
        if len(chosen) < target:
            raise RuntimeError(f"Could only sample {len(chosen)}/{target} negative control pairs.")
        return chosen

    seen_neg: set[tuple[str, str]] = set()
    neg_same_lat = _sample_neg_pairs(od_ids, od_ids, N_NEGATIVE_SAME_LAT // 2, seen_neg)
    neg_same_lat += _sample_neg_pairs(os_ids, os_ids, N_NEGATIVE_SAME_LAT - len(neg_same_lat), seen_neg)
    neg_any_lat = _sample_neg_pairs(all_ids, all_ids, N_NEGATIVE_ANY_LAT, seen_neg)

    feat_cache: dict[str, tuple[list[Any], np.ndarray | None]] = {}

    def _get_feat(iid: str) -> tuple[list[Any], np.ndarray | None]:
        if iid not in feat_cache:
            rgb = load_rgb(repo_root / rows[iid]["image_path"])
            _, _, kps, desc = extract_features(rgb, cv2, sift)
            feat_cache[iid] = (kps, desc)
        return feat_cache[iid]

    neg_records: list[dict[str, Any]] = []
    for group_name, pair_list in (("same_laterality", neg_same_lat), ("any_laterality", neg_any_lat)):
        for ida, idb in pair_list:
            kps_a, desc_a = _get_feat(ida)
            kps_b, desc_b = _get_feat(idb)
            res = match_pair(kps_a, desc_a, kps_b, desc_b, cv2)
            neg_records.append(
                {
                    "image_id_a": ida,
                    "image_id_b": idb,
                    "group": group_name,
                    **_strip_matches(res),
                }
            )

    pos_scores = [r["n_inliers"] for r in pos_records]
    neg_scores = [r["n_inliers"] for r in neg_records]
    calib = compute_threshold_from_controls(pos_scores, neg_scores)

    payload = {
        "method": "SIFT + CLAHE(green, eroded fundus mask) + Lowe 0.75 + RANSAC estimateAffinePartial2D",
        "opencv_version": cv2.__version__,
        "parameters": {
            "work_width": WORK_WIDTH,
            "mask_threshold": MASK_THRESHOLD,
            "mask_erode_frac": MASK_ERODE_FRAC,
            "clahe_clip_limit": CLAHE_CLIP_LIMIT,
            "clahe_tile_grid": list(CLAHE_TILE_GRID),
            "sift_nfeatures": SIFT_NFEATURES,
            "sift_contrast_threshold": SIFT_CONTRAST_THRESHOLD,
            "min_keypoints_per_image": MIN_KEYPOINTS_PER_IMAGE,
            "lowe_ratio": LOWE_RATIO,
            "ransac_reproj_threshold": RANSAC_REPROJ_THRESHOLD,
            "ransac_max_iters": RANSAC_MAX_ITERS,
            "ransac_confidence": RANSAC_CONFIDENCE,
            "control_seed": CONTROL_SEED,
        },
        "mean_interior_mask_fraction": round(float(np.mean(mask_fracs)), 4),
        "calibration": calib,
        "positive_summary_overall": summarize_scores(pos_scores),
        "positive_summary_by_variant": {
            k: summarize_scores(v) for k, v in sorted(pos_by_variant.items())
        },
        "negative_summary_overall": summarize_scores(neg_scores),
        "negative_summary_by_group": {
            grp: summarize_scores([r["n_inliers"] for r in neg_records if r["group"] == grp])
            for grp in ("same_laterality", "any_laterality")
        },
        "positive_controls": pos_records,
        "negative_controls": neg_records,
    }
    calibration_out.parent.mkdir(parents=True, exist_ok=True)
    calibration_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary_out = {
        k: v
        for k, v in payload.items()
        if k not in {"positive_controls", "negative_controls"}
    }
    print(json.dumps(summary_out, indent=2))
    return 0 if calib["separated"] else 2


def write_flagged_html(
    *,
    flagged: list[dict[str, Any]],
    rows: dict[str, dict[str, str]],
    repo_root: Path,
    out_html: Path,
    threshold: int,
    cv2: Any,
    sift: Any,
) -> None:
    """Write a local, gitignored HTML page showing ONLY flagged pairs + inlier matches."""
    out_dir = out_html.parent
    img_dir = out_dir / "imgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    cards: list[str] = []
    for idx, p in enumerate(flagged, start=1):
        ida = p["image_id_a"]
        idb = p["image_id_b"]
        ra = rows[ida]
        rb = rows[idb]
        rgb_a = load_rgb(repo_root / ra["image_path"])
        rgb_b = load_rgb(repo_root / rb["image_path"])
        cg_a, _, kps_a, desc_a = extract_features(rgb_a, cv2, sift)
        cg_b, _, kps_b, desc_b = extract_features(rgb_b, cv2, sift)
        res = match_pair(kps_a, desc_a, kps_b, desc_b, cv2)

        match_vis = cv2.drawMatches(
            cg_a,
            kps_a,
            cg_b,
            kps_b,
            res["inlier_matches"],
            None,
            matchColor=(0, 255, 120),
            singlePointColor=(80, 80, 80),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        vis_name = f"match_{idx:03d}_{ida}_{idb}.jpg"
        Image.fromarray(match_vis, mode="RGB").save(img_dir / vis_name, format="JPEG", quality=88)

        # Save side-by-side color thumbnails
        for iid, rgb in ((ida, rgb_a), (idb, rgb_b)):
            t_path = img_dir / f"{iid}_full.jpg"
            if not t_path.exists():
                im = Image.fromarray(rgb, mode="RGB")
                scale = 480.0 / im.width
                im = im.resize((480, max(1, round(im.height * scale))), resample=Image.Resampling.BILINEAR)
                im.save(t_path, format="JPEG", quality=88)

        cards.append(
            f'<section class="card">'
            f'<h3>#{idx} &mdash; {html.escape(ida)} vs {html.escape(idb)} '
            f'<span class="badge">inliers={p["n_inliers"]} (thr={threshold})</span> '
            f'<span class="badge">pHash d={p["hamming_distance"]}</span> '
            f'<span class="badge">ratio={p["inlier_ratio"]}</span> '
            f'<span class="badge">scale={p["scale"]}</span> '
            f'<span class="badge">rot={p["rotation_deg"]}&deg;</span></h3>'
            f'<p class="meta">A: pat={html.escape(ra["patient_id"])} eye={html.escape(ra["eye"])} '
            f'lbl={html.escape(ra["label_raw"])} ({html.escape(ra["label_mapped"])}) &nbsp;|&nbsp; '
            f'B: pat={html.escape(rb["patient_id"])} eye={html.escape(rb["eye"])} '
            f'lbl={html.escape(rb["label_raw"])} ({html.escape(rb["label_mapped"])}) &nbsp;|&nbsp; '
            f'<strong>HUMAN REVIEW PENDING</strong></p>'
            f'<div class="row">'
            f'<figure><img src="imgs/{html.escape(ida)}_full.jpg"><figcaption>Full A: {html.escape(ida)}</figcaption></figure>'
            f'<figure><img src="imgs/{html.escape(idb)}_full.jpg"><figcaption>Full B: {html.escape(idb)}</figcaption></figure>'
            f'</div>'
            f'<figure style="margin-top:8px;"><img src="imgs/{html.escape(vis_name)}">'
            f'<figcaption>CLAHE green-channel RANSAC inlier matches ({p["n_inliers"]} inliers)</figcaption></figure>'
            f'</section>'
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>GlaucoTrust WP2 — Automated Vessel-Screen Flagged Pairs ({len(flagged)})</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #101418; color: #e6edf3; padding: 18px 22px; }}
.card {{ background: #161b22; border: 1px solid #f85149; border-radius: 8px; padding: 12px 14px; margin-bottom: 16px; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #4a1c1c; color: #ffa198; font-size: 12px; margin-left: 6px; }}
.meta {{ color: #8b949e; font-size: 13px; }}
.row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
figure {{ margin: 0; background: #0d1117; padding: 6px; border-radius: 6px; }}
figure img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
figcaption {{ font-size: 12px; color: #c9d1d9; margin-top: 4px; text-align: center; }}
</style></head><body>
<h1>Flagged Pairs from Automated SIFT/RANSAC Screen ({len(flagged)} pair(s))</h1>
<p><strong>NOT human review.</strong> Control-calibrated threshold: <code>&gt; {threshold}</code> RANSAC inliers.
Nothing has been excluded or merged. Human visual review is <strong>PENDING</strong> for every pair below.</p>
{"".join(cards)}
</body></html>
"""
    out_html.write_text(doc, encoding="utf-8")


def run_screen(
    *,
    repo_root: Path,
    manifest_path: Path,
    candidates_path: Path,
    calibration_path: Path,
    results_out: Path,
    flagged_html_out: Path,
) -> int:
    if not calibration_path.is_file():
        raise RuntimeError(f"Calibration file missing: {calibration_path}. Run --mode validate first.")
    calib_payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    calib = calib_payload["calibration"]
    if not calib.get("separated") or calib.get("threshold_inliers") is None:
        raise RuntimeError("Calibration did not achieve clear control separation; refusing to screen.")
    threshold = int(calib["threshold_inliers"])

    cv2 = _import_cv2()
    sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES, contrastThreshold=SIFT_CONTRAST_THRESHOLD)
    rows = load_manifest_rows(manifest_path)
    cand_data = json.loads(candidates_path.read_text(encoding="utf-8"))
    pairs = cand_data["pairs"]

    feat_cache: dict[str, tuple[list[Any], np.ndarray | None]] = {}

    def _get_feat(iid: str) -> tuple[list[Any], np.ndarray | None]:
        if iid not in feat_cache:
            rgb = load_rgb(repo_root / rows[iid]["image_path"])
            _, _, kps, desc = extract_features(rgb, cv2, sift)
            feat_cache[iid] = (kps, desc)
        return feat_cache[iid]

    screened: list[dict[str, Any]] = []
    for p in pairs:
        kps_a, desc_a = _get_feat(p["image_id_a"])
        kps_b, desc_b = _get_feat(p["image_id_b"])
        res = match_pair(kps_a, desc_a, kps_b, desc_b, cv2)
        low_kp = res["n_kp_a"] < MIN_KEYPOINTS_PER_IMAGE or res["n_kp_b"] < MIN_KEYPOINTS_PER_IMAGE
        flag_reasons: list[str] = []
        if res["n_inliers"] > threshold:
            flag_reasons.append("inliers_above_threshold")
        if low_kp:
            flag_reasons.append("low_keypoints")
        rec = {
            "image_id_a": p["image_id_a"],
            "image_id_b": p["image_id_b"],
            "patient_id_a": p["patient_id_a"],
            "patient_id_b": p["patient_id_b"],
            "same_patient": p["same_patient"],
            "hamming_distance": p["hamming_distance"],
            "flagged": bool(flag_reasons),
            "flag_reasons": flag_reasons,
            **_strip_matches(res),
        }
        screened.append(rec)

    screened_sorted = sorted(
        screened,
        key=lambda r: (-r["n_inliers"], r["hamming_distance"], r["image_id_a"], r["image_id_b"]),
    )
    flagged = [r for r in screened_sorted if r["flagged"]]
    all_scores = [r["n_inliers"] for r in screened_sorted]

    out_payload = {
        "review_type": "AUTOMATED_SCREEN_NOT_HUMAN_REVIEW",
        "opencv_version": cv2.__version__,
        "threshold_inliers": threshold,
        "min_keypoints_per_image": MIN_KEYPOINTS_PER_IMAGE,
        "calibration_summary": calib,
        "total_pairs_screened": len(screened_sorted),
        "flagged_count": len(flagged),
        "flagged_inliers_count": sum(1 for r in flagged if "inliers_above_threshold" in r["flag_reasons"]),
        "flagged_low_keypoints_count": sum(1 for r in flagged if "low_keypoints" in r["flag_reasons"]),
        "flagged_pairs": flagged,
        "score_distribution": summarize_scores(all_scores),
        "score_distribution_by_phash_distance": {
            str(d): summarize_scores([r["n_inliers"] for r in screened_sorted if r["hamming_distance"] == d])
            for d in sorted({r["hamming_distance"] for r in screened_sorted})
        },
        "top_10_pairs": screened_sorted[:10],
        "all_pairs": screened_sorted,
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    if flagged:
        write_flagged_html(
            flagged=flagged,
            rows=rows,
            repo_root=repo_root,
            out_html=flagged_html_out,
            threshold=threshold,
            cv2=cv2,
            sift=sift,
        )

    summary = {k: v for k, v in out_payload.items() if k != "all_pairs"}
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Automated SIFT/RANSAC fundus duplicate screening.")
    parser.add_argument("--mode", choices=["validate", "screen"], required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(r"D:\GlaucoTrust"))
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root
    manifests_dir = repo_root / "data" / "manifests"
    manifest_path = manifests_dir / "papila_manifest.csv"
    candidates_path = manifests_dir / "duplicate_candidates.json"
    calibration_path = manifests_dir / "duplicate_screen_calibration.json"
    results_path = manifests_dir / "duplicate_screen_results.json"
    flagged_html_path = manifests_dir / "duplicate_review_flagged" / "index.html"

    if args.mode == "validate":
        return run_validate(
            repo_root=repo_root,
            manifest_path=manifest_path,
            candidates_path=candidates_path,
            calibration_out=calibration_path,
        )
    return run_screen(
        repo_root=repo_root,
        manifest_path=manifest_path,
        candidates_path=candidates_path,
        calibration_path=calibration_path,
        results_out=results_path,
        flagged_html_out=flagged_html_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
