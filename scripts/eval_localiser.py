"""Zero-shot PAPILA v2 localisation evaluation for Gate G1 (Master Plan §9, D4, D11).

Evaluates a Chákṣu-trained localizer.safetensors strictly zero-shot on all 488 PAPILA v2
eyes against BOTH experts' canonical disc masks (ignoring ' 2.txt' copies per D16).
NEVER trains, tunes thresholds, or retries based on PAPILA results.

G1 pass criterion (Master Plan §9):
  Full ground-truth disc inside the predicted 3x square ONH crop on >= 95% of PAPILA eyes,
  averaged across exp1 and exp2.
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

from glaucotrust.models.segmentation import (
    MASK_THRESHOLD,
    UnetDiscLocalizer,
    build_unet_effb0,
    load_safetensors,
)
from glaucotrust.preprocessing.geometry import (
    DEFAULT_CROP_SCALE,
    MIN_DISC_AREA_FRACTION,
    bbox_iou,
    binary_dice_and_iou,
    compute_disc_bbox_and_crop,
    is_full_mask_inside_box,
)


def _load_make_splits_module() -> Any:
    path = Path(__file__).resolve().parent / "make_splits.py"
    spec = importlib.util.spec_from_file_location("glaucotrust_wp3_raster", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_papila_disc_masks(papila_dir: Path, img_files: dict[str, Path]) -> dict[str, dict[str, np.ndarray]]:
    """Rasterize canonical PAPILA exp1/exp2 disc contours (ignoring ' 2.txt' per D16)."""
    ms = _load_make_splits_module()
    contours: dict[str, Path] = {}
    for p in sorted(papila_dir.rglob("*.txt")):
        if not p.is_file():
            continue
        if not any(part.lower() == "expertssegmentations" for part in p.relative_to(papila_dir).parts[:-1]):
            continue
        if p.name.endswith(" 2.txt"):
            continue
        contours[p.name.lower()] = p

    out: dict[str, dict[str, np.ndarray]] = {}
    for iid, ipath in sorted(img_files.items()):
        with Image.open(ipath) as im:
            w, h = im.size
        d: dict[str, np.ndarray] = {}
        for exp in ("exp1", "exp2"):
            cname = f"{iid.lower()}_disc_{exp}.txt"
            cpath = contours.get(cname)
            if cpath is None:
                raise FileNotFoundError(f"Missing canonical contour {cname}")
            d[exp] = (ms.rasterize_contour_txt(cpath, w, h) > 0).astype(np.uint8)
        out[iid] = d
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-shot PAPILA v2 localisation evaluation (G1).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--papila-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--crop-scale", type=float, default=DEFAULT_CROP_SCALE)
    args = parser.parse_args(argv)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet_effb0(classes=1, encoder_weights=None)
    load_safetensors(model, args.checkpoint, device=device)
    model.to(device)
    loc_svc = UnetDiscLocalizer(
        model,
        device=device,
        crop_scale=args.crop_scale,
        mask_threshold=MASK_THRESHOLD,
        min_disc_area_fraction=MIN_DISC_AREA_FRACTION,
    )

    img_files = {
        p.stem.upper(): p
        for p in sorted(args.papila_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and any(part.lower() == "fundusimages" for part in p.relative_to(args.papila_dir).parts[:-1])
    }
    if len(img_files) != 488:
        raise RuntimeError(f"Expected 488 PAPILA fundus images, found {len(img_files)}")

    gt_masks = _load_papila_disc_masks(args.papila_dir, img_files)

    rows: list[dict[str, Any]] = []
    loc_failed_ids: list[str] = []
    miss_exp1_ids: list[str] = []
    miss_exp2_ids: list[str] = []
    dice_e1: list[float] = []
    dice_e2: list[float] = []
    iou_e1: list[float] = []
    iou_e2: list[float] = []
    biou_e1: list[float] = []
    biou_e2: list[float] = []

    for iid, ipath in sorted(img_files.items()):
        with Image.open(ipath) as im:
            rgb = im.convert("RGB")
        prob_orig, _ = loc_svc.predict_disc_prob(rgb)
        pred_bin = (prob_orig >= MASK_THRESHOLD).astype(np.uint8)
        ok, pred_box, crop_box, area_frac = compute_disc_bbox_and_crop(
            pred_bin,
            crop_scale=args.crop_scale,
            min_disc_area_fraction=MIN_DISC_AREA_FRACTION,
        )
        if not ok or pred_box is None or crop_box is None:
            loc_failed_ids.append(iid)
            in_e1 = False
            in_e2 = False
            miss_exp1_ids.append(iid)
            miss_exp2_ids.append(iid)
            d1 = i1 = b1 = d2 = i2 = b2 = 0.0
        else:
            gt1 = gt_masks[iid]["exp1"]
            gt2 = gt_masks[iid]["exp2"]
            in_e1 = is_full_mask_inside_box(gt1, crop_box)
            in_e2 = is_full_mask_inside_box(gt2, crop_box)
            if not in_e1:
                miss_exp1_ids.append(iid)
            if not in_e2:
                miss_exp2_ids.append(iid)
            d1, i1 = binary_dice_and_iou(pred_bin, gt1)
            d2, i2 = binary_dice_and_iou(pred_bin, gt2)
            _, gb1, _, _ = compute_disc_bbox_and_crop(gt1, min_disc_area_fraction=0.0)
            _, gb2, _, _ = compute_disc_bbox_and_crop(gt2, min_disc_area_fraction=0.0)
            b1 = bbox_iou(pred_box, gb1) if gb1 else 0.0
            b2 = bbox_iou(pred_box, gb2) if gb2 else 0.0

        dice_e1.append(d1)
        dice_e2.append(d2)
        iou_e1.append(i1)
        iou_e2.append(i2)
        biou_e1.append(b1)
        biou_e2.append(b2)
        rows.append(
            {
                "image_id": iid,
                "localized_ok": ok,
                "disc_area_fraction": round(area_frac, 6),
                "full_disc_in_crop_exp1": in_e1,
                "full_disc_in_crop_exp2": in_e2,
                "disc_dice_exp1": round(d1, 5),
                "disc_dice_exp2": round(d2, 5),
                "disc_iou_exp1": round(i1, 5),
                "disc_iou_exp2": round(i2, 5),
                "bbox_iou_exp1": round(b1, 5),
                "bbox_iou_exp2": round(b2, 5),
            }
        )

    n = len(rows)
    rate_e1 = sum(1 for r in rows if r["full_disc_in_crop_exp1"]) / float(n)
    rate_e2 = sum(1 for r in rows if r["full_disc_in_crop_exp2"]) / float(n)
    rate_mean = 0.5 * (rate_e1 + rate_e2)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "evaluation": "zero_shot_papila_v2_g1_localisation",
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest().upper(),
        "crop_scale": args.crop_scale,
        "min_disc_area_fraction": MIN_DISC_AREA_FRACTION,
        "mask_threshold": MASK_THRESHOLD,
        "n_eyes": n,
        "localization_failed_count": len(loc_failed_ids),
        "localization_failed_ids": loc_failed_ids,
        "full_disc_in_crop_exp1": round(rate_e1, 5),
        "full_disc_in_crop_exp2": round(rate_e2, 5),
        "full_disc_in_crop_mean": round(rate_mean, 5),
        "g1_target": 0.95,
        "g1_criterion_met": rate_mean >= 0.95,
        "miss_exp1_count": len(miss_exp1_ids),
        "miss_exp1_ids": miss_exp1_ids,
        "miss_exp2_count": len(miss_exp2_ids),
        "miss_exp2_ids": miss_exp2_ids,
        "mean_disc_dice_exp1": round(float(np.mean(dice_e1)), 5),
        "mean_disc_dice_exp2": round(float(np.mean(dice_e2)), 5),
        "mean_disc_dice_avg": round(0.5 * float(np.mean(dice_e1) + np.mean(dice_e2)), 5),
        "mean_disc_iou_avg": round(0.5 * float(np.mean(iou_e1) + np.mean(iou_e2)), 5),
        "mean_bbox_iou_avg": round(0.5 * float(np.mean(biou_e1) + np.mean(biou_e2)), 5),
        "note": "Zero-shot evaluation ONLY. No PAPILA-informed tuning or retries performed (D4).",
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
