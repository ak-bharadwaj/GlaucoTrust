"""WP6 TTA (K=16) anatomy feature extraction & uncertainty validity audit (Master Plan §§5.2, 6, 9).

Runs strictly zero-shot using G1-approved localizer_d21.safetensors and WP5 segmenter.safetensors.
Computes:
- Per-eye K=16 TTA vCDR features (mean, ddof=0 std, linear q05/q95, valid_rate, available).
- Deterministic SHA-256 hash of sorted feature table (features_hash).
- Uncertainty validity: Spearman rho & error-detection AUROC of vcdr_std vs |vcdr_mean - gt_vcdr|
  (exp1, exp2) and vs inter-expert disagreement |gt_vcdr_exp1 - gt_vcdr_exp2|.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from glaucotrust.anatomy.vcdr import compute_sample_vcdr, summarize_tta_samples
from glaucotrust.models.segmentation import (
    MASK_THRESHOLD,
    UnetDiscLocalizer,
    build_unet_effb0,
    load_safetensors,
)
from glaucotrust.preprocessing.geometry import (
    DEFAULT_CROP_SCALE,
    MIN_DISC_AREA_FRACTION,
    SEGMENTER_SIZE,
    extract_square_crop,
)
from glaucotrust.uncertainty.tta import UnetTtaSegmenter


def _binary_auroc(y_true_bin: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true_bin, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    auc = (float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(auc), 6)


def _load_make_splits_module() -> Any:
    path = Path(__file__).resolve().parent / "make_splits.py"
    spec = importlib.util.spec_from_file_location("glaucotrust_wp6_raster", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract WP6 K=16 TTA anatomy features on PAPILA v2.")
    parser.add_argument("--localizer-checkpoint", type=Path, required=True)
    parser.add_argument("--segmenter-checkpoint", type=Path, required=True)
    parser.add_argument("--papila-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--crop-scale", type=float, default=DEFAULT_CROP_SCALE)
    args = parser.parse_args(argv)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loc_model = build_unet_effb0(classes=1, encoder_weights=None)
    load_safetensors(loc_model, args.localizer_checkpoint, device=device)
    loc_model.to(device)
    loc_svc = UnetDiscLocalizer(
        loc_model,
        device=device,
        crop_scale=args.crop_scale,
        mask_threshold=MASK_THRESHOLD,
        min_disc_area_fraction=MIN_DISC_AREA_FRACTION,
    )

    seg_model = build_unet_effb0(classes=2, encoder_weights=None)
    load_safetensors(seg_model, args.segmenter_checkpoint, device=device)
    seg_model.to(device)
    tta_seg = UnetTtaSegmenter(seg_model, device=device, mask_threshold=MASK_THRESHOLD)

    ms = _load_make_splits_module()
    img_files = {
        p.stem.upper(): p
        for p in sorted(args.papila_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and any(part.lower() == "fundusimages" for part in p.relative_to(args.papila_dir).parts[:-1])
    }
    if len(img_files) != 488:
        raise RuntimeError(f"Expected 488 PAPILA fundus images, found {len(img_files)}")

    contours: dict[str, Path] = {}
    for p in sorted(args.papila_dir.rglob("*.txt")):
        if not p.is_file() or p.name.endswith(" 2.txt"):
            continue
        if any(part.lower() == "expertssegmentations" for part in p.relative_to(args.papila_dir).parts[:-1]):
            contours[p.name.lower()] = p

    rows: list[dict[str, Any]] = []
    n_loc_fail = 0
    n_available = 0
    for iid, ipath in sorted(img_files.items()):
        with Image.open(ipath) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

        gt_vcdr: dict[str, float | None] = {}
        for exp in ("exp1", "exp2"):
            dm = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_disc_{exp}.txt"], w, h) > 0).astype(np.uint8)
            cm = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_cup_{exp}.txt"], w, h) > 0).astype(np.uint8)
            gres = compute_sample_vcdr(dm, cm, crop_box_xyxy=None, outside_max_frac=1.0)
            gt_vcdr[exp] = float(gres["vcdr"]) if gres["vcdr"] is not None else None

        loc_res, _crop_im, tfs = loc_svc.find_disc(rgb)
        if loc_res.status != "ok" or loc_res.crop_box_xyxy is None:
            n_loc_fail += 1
            rows.append(
                {
                    "image_id": iid,
                    "localized_ok": False,
                    "status": "not_run",
                    "available": False,
                    "vcdr_mean": None,
                    "vcdr_std": None,
                    "vcdr_q05": None,
                    "vcdr_q95": None,
                    "valid_rate": None,
                    "n_valid": 0,
                    "n_total": 16,
                    "gt_vcdr_exp1": round(gt_vcdr["exp1"], 6) if gt_vcdr["exp1"] is not None else None,
                    "gt_vcdr_exp2": round(gt_vcdr["exp2"], 6) if gt_vcdr["exp2"] is not None else None,
                    "invalid_reasons": "localization_failed",
                }
            )
            continue

        crop_512, _ = extract_square_crop(rgb, loc_res.crop_box_xyxy, out_size=SEGMENTER_SIZE)
        mask_pairs = tta_seg.samples(crop_512, k=16, crop_transform=tfs["crop"])
        anat, diag = summarize_tta_samples(mask_pairs, crop_box_xyxy=loc_res.crop_box_xyxy)
        if anat.status == "available":
            n_available += 1

        rows.append(
            {
                "image_id": iid,
                "localized_ok": True,
                "status": anat.status,
                "available": anat.status == "available",
                "vcdr_mean": anat.vcdr_mean,
                "vcdr_std": anat.vcdr_std,
                "vcdr_q05": anat.vcdr_tta_q05_q95[0] if anat.vcdr_tta_q05_q95 else None,
                "vcdr_q95": anat.vcdr_tta_q05_q95[1] if anat.vcdr_tta_q05_q95 else None,
                "valid_rate": anat.valid_rate,
                "n_valid": anat.n_valid,
                "n_total": anat.n_total,
                "gt_vcdr_exp1": round(gt_vcdr["exp1"], 6) if gt_vcdr["exp1"] is not None else None,
                "gt_vcdr_exp2": round(gt_vcdr["exp2"], 6) if gt_vcdr["exp2"] is not None else None,
                "invalid_reasons": json.dumps(diag["invalid_reasons"], sort_keys=True),
            }
        )

    # Uncertainty validity analysis on available eyes
    avail = [r for r in rows if r["available"]]
    def _corr_block(key_a: str, errs: list[float]) -> dict[str, Any]:
        stds = np.array([float(r["vcdr_std"]) for r in avail if r[key_a] is not None], dtype=np.float64)
        ea = np.array(errs, dtype=np.float64)
        if len(stds) < 3 or np.std(stds) == 0 or np.std(ea) == 0:
            return {"n": int(len(stds)), "spearman_rho": None, "spearman_p": None, "err_auroc_gt_0_10": None}
        rho, pval = spearmanr(stds, ea)
        y_err_010 = (ea > 0.10).astype(np.int64)
        return {
            "n": int(len(stds)),
            "spearman_rho": round(float(rho), 6),
            "spearman_p": float(f"{pval:.3e}"),
            "err_auroc_gt_0_10": _binary_auroc(y_err_010, stds),
            "err_gt_0_10_count": int(y_err_010.sum()),
        }

    err1 = [abs(float(r["vcdr_mean"]) - float(r["gt_vcdr_exp1"])) for r in avail if r["gt_vcdr_exp1"] is not None]
    err2 = [abs(float(r["vcdr_mean"]) - float(r["gt_vcdr_exp2"])) for r in avail if r["gt_vcdr_exp2"] is not None]
    disagree = [
        abs(float(r["gt_vcdr_exp1"]) - float(r["gt_vcdr_exp2"]))
        for r in avail
        if r["gt_vcdr_exp1"] is not None and r["gt_vcdr_exp2"] is not None
    ]
    stds_d = np.array(
        [float(r["vcdr_std"]) for r in avail if r["gt_vcdr_exp1"] is not None and r["gt_vcdr_exp2"] is not None],
        dtype=np.float64,
    )
    rho_dis, p_dis = spearmanr(stds_d, np.array(disagree, dtype=np.float64)) if len(stds_d) >= 3 else (float("nan"), float("nan"))

    # Deterministic features hash (independent of timestamps)
    canonical_rows = [
        {k: r[k] for k in ("image_id", "available", "vcdr_mean", "vcdr_std", "vcdr_q05", "vcdr_q95", "valid_rate", "n_valid")}
        for r in rows
    ]
    features_hash = hashlib.sha256(
        json.dumps(canonical_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest().upper()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_json = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "task": "wp6_tta_k16_anatomy_features",
        "g3_status": "FAIL_ACCEPTED_NO_RETRY_D4",
        "localizer_checkpoint_sha256": hashlib.sha256(args.localizer_checkpoint.read_bytes()).hexdigest().upper(),
        "segmenter_checkpoint_sha256": hashlib.sha256(args.segmenter_checkpoint.read_bytes()).hexdigest().upper(),
        "features_hash": features_hash,
        "tta_k": 16,
        "n_eyes": len(rows),
        "n_localization_failed": n_loc_fail,
        "n_available": n_available,
        "n_unavailable": len(rows) - n_available,
        "availability_rate": round(n_available / float(len(rows)), 6),
        "unavailable_ids": [r["image_id"] for r in rows if not r["available"]],
        "uncertainty_validity": {
            "note": "q05-q95 is a TTA perturbation spread, not a confidence interval. G3 failed; exploratory only.",
            "vs_error_exp1": _corr_block("gt_vcdr_exp1", err1),
            "vs_error_exp2": _corr_block("gt_vcdr_exp2", err2),
            "vs_inter_expert_disagreement": {
                "n": int(len(stds_d)),
                "spearman_rho": round(float(rho_dis), 6) if np.isfinite(rho_dis) else None,
                "spearman_p": float(f"{p_dis:.3e}") if np.isfinite(p_dis) else None,
            },
        },
        "vcdr_std_summary_available": {
            "mean": round(float(np.mean([float(r["vcdr_std"]) for r in avail])), 6) if avail else None,
            "median": round(float(np.median([float(r["vcdr_std"]) for r in avail])), 6) if avail else None,
            "max": round(float(np.max([float(r["vcdr_std"]) for r in avail])), 6) if avail else None,
        },
        "rows": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out_json.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
