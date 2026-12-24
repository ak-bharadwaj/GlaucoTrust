"""WP5 S0 zero-shot PAPILA v2 disc/cup segmentation evaluation (Master Plan §§5.2, 6, 9; D4, D11 §C, D12).

Evaluates the Chákṣu-trained segmenter on crops produced by the G1-approved localiser
(localizer_d21.safetensors), strictly zero-shot against BOTH PAPILA experts (originals only per D16).
No PAPILA-informed tuning or retries permitted at G3 (D4 strictly enforced).

G3 pass criteria (mean across exp1 and exp2):
  disc Dice >= 0.90, cup Dice >= 0.75, vCDR MAE <= 0.10, valid rate >= 90%.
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
    SEGMENTER_SIZE,
    binary_dice_and_iou,
    extract_square_crop,
    imagenet_normalize,
    invert_crop_array,
    largest_connected_component,
)


def compute_vcdr_from_masks(
    disc_mask: np.ndarray,
    cup_mask: np.ndarray,
    *,
    crop_box_xyxy: tuple[int, int, int, int] | None = None,
    outside_max_frac: float = 0.05,
) -> dict[str, Any]:
    """Apply Master Plan §5.2 & D12 validity checks and inclusive vertical extent vCDR."""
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
        # Check against crop box boundaries (inclusive min, exclusive max)
        touches_border = bool(
            int(xs_d.min()) <= cx0
            or int(xs_d.max()) >= cx1 - 1
            or int(ys_d.min()) <= cy0
            or int(ys_d.max()) >= cy1 - 1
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
    # D12: inclusive vertical extent (y_max - y_min + 1)
    d_h = int(ys_d.max()) - int(ys_d.min()) + 1
    c_h = int(ys_c.max()) - int(ys_c.min()) + 1
    return {
        "valid": True,
        "reason": "",
        "outside_frac": round(outside_frac, 6),
        "vcdr": round(float(c_h) / float(d_h), 6),
        "disc_empty": False,
        "cup_empty": False,
    }


def _load_make_splits_module() -> Any:
    path = Path(__file__).resolve().parent / "make_splits.py"
    spec = importlib.util.spec_from_file_location("glaucotrust_wp5_raster", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP5 S0 zero-shot PAPILA v2 segmentation eval.")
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
    seg_model.to(device).eval()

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
        if not p.is_file():
            continue
        if not any(part.lower() == "expertssegmentations" for part in p.relative_to(args.papila_dir).parts[:-1]):
            continue
        if p.name.endswith(" 2.txt"):
            continue
        contours[p.name.lower()] = p

    rows: list[dict[str, Any]] = []
    invalid_list: list[dict[str, str]] = []
    d_dice_e1, d_dice_e2 = [], []
    c_dice_e1, c_dice_e2 = [], []
    d_iou_e1, d_iou_e2 = [], []
    c_iou_e1, c_iou_e2 = [], []
    vcdr_err_e1, vcdr_err_e2 = [], []
    n_valid = 0
    n_loc_fail = 0

    for iid, ipath in sorted(img_files.items()):
        with Image.open(ipath) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
        gt: dict[str, dict[str, np.ndarray]] = {}
        gt_vcdr: dict[str, float | None] = {}
        for exp in ("exp1", "exp2"):
            dm = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_disc_{exp}.txt"], w, h) > 0).astype(np.uint8)
            cm = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_cup_{exp}.txt"], w, h) > 0).astype(np.uint8)
            gt[exp] = {"disc": dm, "cup": cm}
            g_res = compute_vcdr_from_masks(dm, cm, crop_box_xyxy=None, outside_max_frac=1.0)
            gt_vcdr[exp] = g_res["vcdr"]

        loc_res, crop_im, tfs = loc_svc.find_disc(rgb)
        if loc_res.status != "ok" or crop_im is None or loc_res.crop_box_xyxy is None:
            n_loc_fail += 1
            invalid_list.append({"image_id": iid, "reason": "localization_failed"})
            dd1 = di1 = cd1 = ci1 = dd2 = di2 = cd2 = ci2 = 0.0
            valid = False
            reason = "localization_failed"
            pred_vcdr = None
        else:
            crop_512, _ = extract_square_crop(rgb, loc_res.crop_box_xyxy, out_size=SEGMENTER_SIZE)
            x = torch.from_numpy(imagenet_normalize(crop_512)).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.sigmoid(seg_model(x))[0].detach().cpu().numpy().astype(np.float32)
            # D12: bilinear inverse-warp on continuous prob maps, then threshold at 0.5
            disc_prob_full = invert_crop_array(probs[0], tfs["crop"], is_mask=False)
            cup_prob_full = invert_crop_array(probs[1], tfs["crop"], is_mask=False)
            disc_pred_raw = (disc_prob_full >= MASK_THRESHOLD).astype(np.uint8)
            cup_pred_raw = (cup_prob_full >= MASK_THRESHOLD).astype(np.uint8)

            v_res = compute_vcdr_from_masks(
                disc_pred_raw,
                cup_pred_raw,
                crop_box_xyxy=loc_res.crop_box_xyxy,
                outside_max_frac=0.05,
            )
            valid = bool(v_res["valid"])
            reason = str(v_res["reason"])
            pred_vcdr = v_res["vcdr"]
            if valid:
                n_valid += 1
            else:
                invalid_list.append({"image_id": iid, "reason": reason})

            # D11 §C: non-empty invalid masks KEEP computed Dice/IoU; empty gets 0.
            disc_pred_eval = np.zeros_like(disc_pred_raw) if v_res["disc_empty"] else largest_connected_component(disc_pred_raw)
            cup_pred_eval = np.zeros_like(cup_pred_raw) if v_res["cup_empty"] else largest_connected_component(cup_pred_raw)
            dd1, di1 = binary_dice_and_iou(disc_pred_eval, gt["exp1"]["disc"])
            cd1, ci1 = binary_dice_and_iou(cup_pred_eval, gt["exp1"]["cup"])
            dd2, di2 = binary_dice_and_iou(disc_pred_eval, gt["exp2"]["disc"])
            cd2, ci2 = binary_dice_and_iou(cup_pred_eval, gt["exp2"]["cup"])

        d_dice_e1.append(dd1)
        d_dice_e2.append(dd2)
        c_dice_e1.append(cd1)
        c_dice_e2.append(cd2)
        d_iou_e1.append(di1)
        d_iou_e2.append(di2)
        c_iou_e1.append(ci1)
        c_iou_e2.append(ci2)
        e1 = abs(pred_vcdr - gt_vcdr["exp1"]) if (pred_vcdr is not None and gt_vcdr["exp1"] is not None) else None
        e2 = abs(pred_vcdr - gt_vcdr["exp2"]) if (pred_vcdr is not None and gt_vcdr["exp2"] is not None) else None
        if e1 is not None:
            vcdr_err_e1.append(e1)
        if e2 is not None:
            vcdr_err_e2.append(e2)

        rows.append(
            {
                "image_id": iid,
                "localized_ok": loc_res.status == "ok",
                "valid": valid,
                "invalid_reason": reason,
                "pred_vcdr": pred_vcdr,
                "gt_vcdr_exp1": gt_vcdr["exp1"],
                "gt_vcdr_exp2": gt_vcdr["exp2"],
                "vcdr_abs_err_exp1": round(e1, 6) if e1 is not None else "",
                "vcdr_abs_err_exp2": round(e2, 6) if e2 is not None else "",
                "disc_dice_exp1": round(dd1, 5),
                "disc_dice_exp2": round(dd2, 5),
                "cup_dice_exp1": round(cd1, 5),
                "cup_dice_exp2": round(cd2, 5),
                "disc_iou_exp1": round(di1, 5),
                "disc_iou_exp2": round(di2, 5),
                "cup_iou_exp1": round(ci1, 5),
                "cup_iou_exp2": round(ci2, 5),
            }
        )

    n = len(rows)
    disc_dice_avg = 0.5 * float(np.mean(d_dice_e1) + np.mean(d_dice_e2))
    cup_dice_avg = 0.5 * float(np.mean(c_dice_e1) + np.mean(c_dice_e2))
    mae_e1 = float(np.mean(vcdr_err_e1)) if vcdr_err_e1 else float("nan")
    mae_e2 = float(np.mean(vcdr_err_e2)) if vcdr_err_e2 else float("nan")
    vcdr_mae_avg = 0.5 * (mae_e1 + mae_e2)
    valid_rate = n_valid / float(n)

    g3_checks = {
        "disc_dice_ge_0_90": disc_dice_avg >= 0.90,
        "cup_dice_ge_0_75": cup_dice_avg >= 0.75,
        "vcdr_mae_le_0_10": vcdr_mae_avg <= 0.10,
        "valid_rate_ge_0_90": valid_rate >= 0.90,
    }

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "evaluation": "wp5_s0_zero_shot_papila_v2",
        "d4_strict_no_g3_retry": True,
        "localizer_checkpoint_sha256": hashlib.sha256(args.localizer_checkpoint.read_bytes()).hexdigest().upper(),
        "segmenter_checkpoint_sha256": hashlib.sha256(args.segmenter_checkpoint.read_bytes()).hexdigest().upper(),
        "n_eyes": n,
        "localization_failed_count": n_loc_fail,
        "valid_count": n_valid,
        "valid_rate": round(valid_rate, 5),
        "n_vcdr_undefined_exp1": n - len(vcdr_err_e1),
        "n_vcdr_undefined_exp2": n - len(vcdr_err_e2),
        "disc_dice_exp1": round(float(np.mean(d_dice_e1)), 5),
        "disc_dice_exp2": round(float(np.mean(d_dice_e2)), 5),
        "disc_dice_avg": round(disc_dice_avg, 5),
        "cup_dice_exp1": round(float(np.mean(c_dice_e1)), 5),
        "cup_dice_exp2": round(float(np.mean(c_dice_e2)), 5),
        "cup_dice_avg": round(cup_dice_avg, 5),
        "disc_iou_avg": round(0.5 * float(np.mean(d_iou_e1) + np.mean(d_iou_e2)), 5),
        "cup_iou_avg": round(0.5 * float(np.mean(c_iou_e1) + np.mean(c_iou_e2)), 5),
        "vcdr_mae_exp1": round(mae_e1, 5),
        "vcdr_mae_exp2": round(mae_e2, 5),
        "vcdr_mae_avg": round(vcdr_mae_avg, 5),
        "g3_checks": g3_checks,
        "g3_all_criteria_met": all(g3_checks.values()),
        "invalid_eyes_count": len(invalid_list),
        "invalid_eyes": invalid_list,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
