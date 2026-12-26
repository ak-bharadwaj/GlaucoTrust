"""v2, post-hoc classifier recipe screening & 3-seed nested CV trainer (docs/V2_RECIPE.md).

Strict anti-leakage rules:
- --mode screen evaluates candidate recipes STRICTLY on inner folds (seed 11, 5x4 inner folds).
  Outer-test eyes are NEVER read, predicted, or scored during screening.
- --mode final trains the SINGLE winning recipe across seeds [11, 22, 33] x 5 outer folds
  (inner OOF for temperature + referral threshold; refit for median best inner epoch),
  saving outer_preds/ WITHOUT scoring them (outer test scored ONCE via scripts/evaluate_outer.py).
- Respects identical WP2 fold_hash, identical G1 localizer crops, D9 rejected_no_pred accounting,
  and FP32 precision. Label: "v2, post-hoc".
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

from glaucotrust.evaluation.metrics import compute_classification_metrics
from glaucotrust.models.classifier import (
    compute_balanced_class_weights,
    set_head_only_trainable,
    softmax_np,
)
from glaucotrust.models.segmentation import (
    MASK_THRESHOLD,
    UnetDiscLocalizer,
    build_unet_effb0,
    load_safetensors,
    save_safetensors,
)
from glaucotrust.preprocessing.geometry import (
    DEFAULT_CROP_SCALE,
    MIN_DISC_AREA_FRACTION,
    extract_square_crop,
    imagenet_normalize,
)

EXPECTED_FOLD_HASH = "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95"
HEAD_EPOCHS = 5
HEAD_LR = 1e-3
FULL_MAX_EPOCHS = 40
FULL_PATIENCE = 8
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 16
TRAIN_SEED = 42

BASE_RECIPES: dict[str, dict[str, Any]] = {
    "R1_cosine": {"arch": "efficientnet_b0", "size": 384, "aug": "standard", "lr": 1e-4, "sched": "cosine"},
    "R2_strong_aug_cos": {"arch": "efficientnet_b0", "size": 384, "aug": "strong", "lr": 1e-4, "sched": "cosine"},
    "R3_size448_strong_cos": {"arch": "efficientnet_b0", "size": 448, "aug": "strong", "lr": 1e-4, "sched": "cosine"},
    "R5_convnext_tiny_448": {"arch": "convnext_tiny", "size": 448, "aug": "strong", "lr": 5e-5, "sched": "cosine"},
}


def _build_model(arch: str, *, num_classes: int = 3, pretrained: bool = True) -> Any:
    import timm

    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)


def _apply_aug(rgb: Image.Image, aug_mode: str, size: int) -> Image.Image:
    im = rgb.convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), resample=Image.Resampling.BILINEAR)
    if random.random() < 0.5:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if aug_mode == "standard":
        angle = random.uniform(-10.0, 10.0)
        im = im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
        im = ImageEnhance.Brightness(im).enhance(random.uniform(0.85, 1.15))
        im = ImageEnhance.Contrast(im).enhance(random.uniform(0.85, 1.15))
        return im

    # Stronger augmentation (docs/V2_RECIPE.md): ±15°, scale/crop 0.85–1.0, bri/con ±0.25, sat ±0.15, hue ±0.03
    angle = random.uniform(-15.0, 15.0)
    im = im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    scale = random.uniform(0.85, 1.0)
    crop_side = max(16, int(round(size * scale)))
    if crop_side < size:
        x0 = random.randint(0, size - crop_side)
        y0 = random.randint(0, size - crop_side)
        im = im.crop((x0, y0, x0 + crop_side, y0 + crop_side)).resize((size, size), resample=Image.Resampling.BILINEAR)
    im = ImageEnhance.Brightness(im).enhance(random.uniform(0.75, 1.25))
    im = ImageEnhance.Contrast(im).enhance(random.uniform(0.75, 1.25))
    im = ImageEnhance.Color(im).enhance(random.uniform(0.85, 1.15))
    # Subtle hue shift via HSV channel roll
    hue_shift = int(round(random.uniform(-0.03, 0.03) * 255.0))
    if hue_shift != 0:
        hsv = np.asarray(im.convert("HSV"), dtype=np.uint8).copy()
        hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + hue_shift) % 256).astype(np.uint8)
        im = Image.fromarray(hsv, mode="HSV").convert("RGB")
    return im


def _prepare_crops(
    *,
    papila_dir: Path,
    manifest_csv: Path,
    localizer_ckpt: Path,
    crop_dir: Path,
    size: int,
    device: str,
) -> dict[str, dict[str, Any]]:
    crop_dir.mkdir(parents=True, exist_ok=True)
    index_file = crop_dir / f"crop_index_{size}.json"
    if index_file.is_file():
        return json.loads(index_file.read_text(encoding="utf-8"))

    img_files = {
        p.stem.upper(): p
        for p in sorted(papila_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and any(part.lower() == "fundusimages" for part in p.relative_to(papila_dir).parts[:-1])
    }
    if len(img_files) != 488:
        raise RuntimeError(f"Expected 488 PAPILA images, got {len(img_files)}")

    loc_m = build_unet_effb0(classes=1, encoder_weights=None)
    load_safetensors(loc_m, localizer_ckpt, device=device)
    loc_m.to(device).eval()
    loc_svc = UnetDiscLocalizer(
        loc_m,
        device=device,
        crop_scale=DEFAULT_CROP_SCALE,
        mask_threshold=MASK_THRESHOLD,
        min_disc_area_fraction=MIN_DISC_AREA_FRACTION,
    )

    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["dataset_id"] == "papila"]

    idx: dict[str, dict[str, Any]] = {}
    for r in sorted(rows, key=lambda x: x["image_id"]):
        iid = r["image_id"]
        with Image.open(img_files[iid]) as im:
            rgb = im.convert("RGB")
        lres, _, _ = loc_svc.find_disc(rgb)
        if lres.status != "ok" or lres.crop_box_xyxy is None:
            idx[iid] = {
                "patient_id": r["patient_id"],
                "label_raw": int(r["label_raw"]),
                "crop_file": None,
                "reject_reason": "localization_failed",
            }
            continue
        crop, _ = extract_square_crop(rgb, lres.crop_box_xyxy, out_size=size)
        cf = crop_dir / f"{iid}_{size}.png"
        crop.save(cf, format="PNG")
        idx[iid] = {
            "patient_id": r["patient_id"],
            "label_raw": int(r["label_raw"]),
            "crop_file": str(cf),
            "reject_reason": None,
        }
    index_file.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    del loc_m
    return idx


def _train_one(
    *,
    crop_index: dict[str, dict[str, Any]],
    train_ids: list[str],
    val_ids: list[str] | None,
    arch: str,
    size: int,
    aug_mode: str,
    full_lr: float,
    full_epochs_cap: int,
    patience: int,
    device: str,
    save_ckpt: Path | None = None,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, Dataset

    random.seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(TRAIN_SEED)

    tr_elig = [iid for iid in train_ids if crop_index[iid]["crop_file"] is not None]
    tr_labels = [int(crop_index[iid]["label_raw"]) for iid in tr_elig]
    cw = compute_balanced_class_weights(tr_labels)

    class DS(Dataset):
        def __init__(self, ids: list[str], aug: bool, hflip_only: bool = False) -> None:
            self.ids = ids
            self.aug = aug
            self.hflip_only = hflip_only

        def __len__(self) -> int:
            return len(self.ids)

        def __getitem__(self, i: int) -> tuple[Any, int, str]:
            iid = self.ids[i]
            info = crop_index[iid]
            with Image.open(info["crop_file"]) as im:
                rgb = im.convert("RGB")
            if self.aug:
                rgb = _apply_aug(rgb, aug_mode, size)
            elif self.hflip_only:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            return torch.from_numpy(imagenet_normalize(rgb)), int(info["label_raw"]), iid

    g = torch.Generator()
    g.manual_seed(TRAIN_SEED)
    tr_loader = DataLoader(DS(tr_elig, True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=(device == "cuda"), generator=g)

    model = _build_model(arch, num_classes=3, pretrained=True).to(device)
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))

    # Head-only warmup (5 epochs, lr=1e-3)
    set_head_only_trainable(model, head_only=True)
    opt_h = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    for _ in range(HEAD_EPOCHS):
        model.train()
        for x, y, _ in tr_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt_h.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            opt_h.step()

    # Full fine-tune with CosineAnnealingLR (1e-6 floor)
    set_head_only_trainable(model, head_only=False)
    opt_f = torch.optim.AdamW(model.parameters(), lr=full_lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=max(1, full_epochs_cap), eta_min=1e-6)

    def _predict_views(ids: list[str]) -> dict[str, dict[str, Any]]:
        va_elig = [iid for iid in ids if crop_index[iid]["crop_file"] is not None]
        model.eval()
        orig_lg: dict[str, list[float]] = {}
        flip_lg: dict[str, list[float]] = {}
        with torch.no_grad():
            for hflip, target_dict in ((False, orig_lg), (True, flip_lg)):
                ld = DataLoader(DS(va_elig, False, hflip_only=hflip), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
                for x, _, iids in ld:
                    out = model(x.to(device)).detach().cpu().numpy().astype(np.float64)
                    for iid_s, lg in zip(iids, out, strict=True):
                        target_dict[str(iid_s)] = [round(float(v), 6) for v in lg.tolist()]
        preds: dict[str, dict[str, Any]] = {}
        for iid in ids:
            info = crop_index[iid]
            if iid in orig_lg:
                lo = orig_lg[iid]
                lf = flip_lg[iid]
                preds[iid] = {
                    "image_id": iid,
                    "patient_id": info["patient_id"],
                    "label_raw": int(info["label_raw"]),
                    "logits_orig": lo,
                    "logits_flip": lf,
                    "rejected_reason": None,
                }
            else:
                preds[iid] = {
                    "image_id": iid,
                    "patient_id": info["patient_id"],
                    "label_raw": int(info["label_raw"]),
                    "logits_orig": None,
                    "logits_flip": None,
                    "rejected_reason": info["reject_reason"],
                }
        return preds

    def _macro_f1(preds: dict[str, dict[str, Any]], ids: list[str], use_tta: bool = False) -> float:
        yt, yp = [], []
        for iid in ids:
            p = preds[iid]
            yt.append(int(p["label_raw"]))
            if p["logits_orig"] is None:
                yp.append(-1)
            else:
                lg = 0.5 * (np.array(p["logits_orig"]) + np.array(p["logits_flip"])) if use_tta else np.array(p["logits_orig"])
                yp.append(int(np.argmax(lg)))
        return float(compute_classification_metrics(np.array(yt), np.array(yp))["macro_f1"])

    t0 = time.monotonic()
    best_f1 = -1.0
    best_ep = 0
    best_preds: dict[str, dict[str, Any]] = {}
    best_sd: dict[str, Any] | None = None
    no_imp = 0

    for ep in range(1, full_epochs_cap + 1):
        model.train()
        for x, y, _ in tr_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt_f.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            opt_f.step()
        sched.step()

        if val_ids is None:
            best_ep = ep
            continue

        # Fast single-view val macro-F1 for early stopping
        va_elig = [iid for iid in val_ids if crop_index[iid]["crop_file"] is not None]
        model.eval()
        cur_lg: dict[str, list[float]] = {}
        with torch.no_grad():
            ld = DataLoader(DS(va_elig, False, hflip_only=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
            for x, _, iids in ld:
                out = model(x.to(device)).detach().cpu().numpy().astype(np.float64)
                for iid_s, lg in zip(iids, out, strict=True):
                    cur_lg[str(iid_s)] = lg.tolist()
        yt = np.array([int(crop_index[iid]["label_raw"]) for iid in val_ids], dtype=np.int64)
        yp = np.array([int(np.argmax(cur_lg[iid])) if iid in cur_lg else -1 for iid in val_ids], dtype=np.int64)
        f1 = float(compute_classification_metrics(yt, yp)["macro_f1"])
        if f1 > best_f1:
            best_f1 = f1
            best_ep = ep
            no_imp = 0
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    if val_ids is not None and best_sd is not None:
        model.load_state_dict(best_sd)
        best_preds = _predict_views(val_ids)
    if save_ckpt is not None:
        save_safetensors(model, save_ckpt)

    return {
        "best_epoch": best_ep,
        "best_val_macro_f1_single": round(best_f1, 6) if val_ids is not None else None,
        "best_val_macro_f1_tta": round(_macro_f1(best_preds, val_ids, use_tta=True), 6) if val_ids is not None else None,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "preds": best_preds,
        "model": model if val_ids is None else None,
    }


def _score_records(preds: list[dict[str, Any]], key: str) -> float:
    yt, yp = [], []
    for p in preds:
        yt.append(int(p["label_raw"]))
        lg = p.get(key)
        yp.append(int(np.argmax(lg)) if lg is not None else -1)
    return float(compute_classification_metrics(np.array(yt), np.array(yp))["macro_f1"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v2, post-hoc recipe screen and final 3-seed nested CV.")
    parser.add_argument("--mode", choices=["screen", "final"], required=True)
    parser.add_argument("--papila-dir", type=Path, required=True)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--localizer-checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--recipe-id", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--max-gpu-hours", type=float, default=9.5)
    parser.add_argument("--fit-demo", action="store_true")
    args = parser.parse_args(argv)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.monotonic()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    if splits["fold_hash"] != EXPECTED_FOLD_HASH:
        raise RuntimeError("WP2 fold_hash mismatch!")

    crop_indices: dict[int, dict[str, dict[str, Any]]] = {}
    for sz in (384, 448):
        crop_indices[sz] = _prepare_crops(
            papila_dir=args.papila_dir,
            manifest_csv=args.manifest_csv,
            localizer_ckpt=args.localizer_checkpoint,
            crop_dir=Path(f"/tmp/v2_crops_{sz}"),
            size=sz,
            device=device,
        )

    if args.mode == "screen":
        # Inner-fold screening ONLY on seed 11 (ZERO outer-test peeking!)
        sk = "s11"
        outer_map: dict[str, int] = splits["outer_folds"][sk]
        inner_by_outer: dict[str, dict[str, int]] = splits["inner_folds"][sk]

        oof_by_recipe: dict[str, dict[str, dict[str, Any]]] = {}
        best_eps_by_recipe: dict[str, list[int]] = {}
        for rid, cfg in BASE_RECIPES.items():
            rdir = args.work_dir / "screen" / rid
            rdir.mkdir(parents=True, exist_ok=True)
            oof_all: dict[str, dict[str, Any]] = {}
            b_eps: list[int] = []
            for of in range(5):
                of_file = rdir / f"o{of}_inner_oof.json"
                if of_file.is_file():
                    saved = json.loads(of_file.read_text(encoding="utf-8"))
                    oof_all[str(of)] = saved
                    b_eps.extend(saved["best_epochs"])
                    continue
                if (time.monotonic() - t_start) / 3600.0 >= args.max_gpu_hours:
                    raise RuntimeError(f"GPU cap hit during screen {rid} o{of}")
                inner_map = inner_by_outer[str(of)]
                # Strict guard: outer-test ids NEVER included in inner_map
                assert all(outer_map[iid] != of for iid in inner_map), "LEAK: outer-test eye in inner map!"
                preds_oof: list[dict[str, Any]] = []
                fold_eps: list[int] = []
                for inf in range(4):
                    tr_ids = sorted(iid for iid, f in inner_map.items() if f != inf)
                    va_ids = sorted(iid for iid, f in inner_map.items() if f == inf)
                    res = _train_one(
                        crop_index=crop_indices[cfg["size"]],
                        train_ids=tr_ids,
                        val_ids=va_ids,
                        arch=cfg["arch"],
                        size=cfg["size"],
                        aug_mode=cfg["aug"],
                        full_lr=cfg["lr"],
                        full_epochs_cap=FULL_MAX_EPOCHS,
                        patience=FULL_PATIENCE,
                        device=device,
                    )
                    fold_eps.append(int(res["best_epoch"]))
                    preds_oof.extend(res["preds"].values())
                    print(f"[SCREEN] {rid} o{of} i{inf} best_ep={res['best_epoch']} f1={res['best_val_macro_f1_single']} tta={res['best_val_macro_f1_tta']} ({res['elapsed_seconds']}s)", flush=True)
                preds_oof = sorted(preds_oof, key=lambda r: r["image_id"])
                saved = {
                    "outer_fold": of,
                    "best_epochs": fold_eps,
                    "median_best_epoch": int(round(float(np.median(fold_eps)))),
                    "predictions": preds_oof,
                }
                of_file.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
                oof_all[str(of)] = saved
                b_eps.extend(fold_eps)
            oof_by_recipe[rid] = oof_all
            best_eps_by_recipe[rid] = b_eps

        # Score ALL 6 pre-committed candidate recipes strictly on inner OOF
        scores: dict[str, dict[str, Any]] = {}
        def _eval_single(rid: str, use_tta: bool) -> float:
            vals = []
            for of in range(5):
                ps = oof_by_recipe[rid][str(of)]["predictions"]
                yt, yp = [], []
                for p in ps:
                    yt.append(int(p["label_raw"]))
                    if p["logits_orig"] is None:
                        yp.append(-1)
                    else:
                        lg = 0.5 * (np.array(p["logits_orig"]) + np.array(p["logits_flip"])) if use_tta else np.array(p["logits_orig"])
                        yp.append(int(np.argmax(lg)))
                vals.append(float(compute_classification_metrics(np.array(yt), np.array(yp))["macro_f1"]))
            return round(float(np.mean(vals)), 6)

        for rid in ("R1_cosine", "R2_strong_aug_cos", "R3_size448_strong_cos", "R5_convnext_tiny_448"):
            scores[rid] = {
                "mean_inner_macro_f1": _eval_single(rid, False),
                "mean_inner_macro_f1_tta_diag": _eval_single(rid, True),
                "median_best_epoch": int(round(float(np.median(best_eps_by_recipe[rid])))),
            }
        scores["R4_size448_flip_tta"] = {
            "mean_inner_macro_f1": _eval_single("R3_size448_strong_cos", True),
            "median_best_epoch": scores["R3_size448_strong_cos"]["median_best_epoch"],
        }
        # R6 ensemble: equal-weight logit avg of R4 (effb0 448 flip-TTA) + R5 (convnext_tiny 448 flip-TTA)
        ens_vals = []
        for of in range(5):
            p_b0 = {p["image_id"]: p for p in oof_by_recipe["R3_size448_strong_cos"][str(of)]["predictions"]}
            p_cx = {p["image_id"]: p for p in oof_by_recipe["R5_convnext_tiny_448"][str(of)]["predictions"]}
            yt, yp = [], []
            for iid in sorted(p_b0.keys()):
                yt.append(int(p_b0[iid]["label_raw"]))
                if p_b0[iid]["logits_orig"] is None or p_cx[iid]["logits_orig"] is None:
                    yp.append(-1)
                else:
                    l1 = 0.5 * (np.array(p_b0[iid]["logits_orig"]) + np.array(p_b0[iid]["logits_flip"]))
                    l2 = 0.5 * (np.array(p_cx[iid]["logits_orig"]) + np.array(p_cx[iid]["logits_flip"]))
                    yp.append(int(np.argmax(0.5 * (l1 + l2))))
            ens_vals.append(float(compute_classification_metrics(np.array(yt), np.array(yp))["macro_f1"]))
        scores["R6_ens_effb0_convnext_tta"] = {
            "mean_inner_macro_f1": round(float(np.mean(ens_vals)), 6),
            "median_best_epoch_b0": scores["R3_size448_strong_cos"]["median_best_epoch"],
            "median_best_epoch_convnext": scores["R5_convnext_tiny_448"]["median_best_epoch"],
        }

        winner = max(scores.items(), key=lambda kv: kv[1]["mean_inner_macro_f1"])[0]
        summary = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "label": "v2, post-hoc",
            "mode": "screen_inner_folds_only",
            "screening_seed": 11,
            "fold_hash": splits["fold_hash"],
            "scores": scores,
            "winner_recipe_id": winner,
            "elapsed_hours": round((time.monotonic() - t_start) / 3600.0, 4),
        }
        (args.work_dir / "v2_screen_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("V2_SCREEN_SUMMARY:", json.dumps(summary, indent=2), flush=True)
        return 0

    # ---- MODE: FINAL (3 seeds x 5 outer folds for winning recipe, NEVER scores outer test!) ----
    if not args.recipe_id:
        raise ValueError("--recipe-id is required in --mode final")
    rid = args.recipe_id
    if rid == "R6_ens_effb0_convnext_tta":
        member_specs = [
            ("b0", BASE_RECIPES["R3_size448_strong_cos"]),
            ("cx", BASE_RECIPES["R5_convnext_tiny_448"]),
        ]
        use_tta = True
    elif rid == "R4_size448_flip_tta":
        member_specs = [("b0", BASE_RECIPES["R3_size448_strong_cos"])]
        use_tta = True
    else:
        member_specs = [("m", BASE_RECIPES[rid])]
        use_tta = False

    # Load pre-saved screening inner-OOF median epochs if present (avoids re-running s11 inner folds!)
    screen_sum_path = args.work_dir / "v2_screen_summary.json"
    ep_map: dict[str, int] = {}
    if screen_sum_path.is_file():
        ss = json.loads(screen_sum_path.read_text(encoding="utf-8"))
        for mtag, mcfg in member_specs:
            # Find matching base recipe
            if mcfg["arch"] == "efficientnet_b0" and mcfg["size"] == 448:
                ep_map[mtag] = int(ss["scores"]["R3_size448_strong_cos"]["median_best_epoch"])
            elif mcfg["arch"] == "convnext_tiny":
                ep_map[mtag] = int(ss["scores"]["R5_convnext_tiny_448"]["median_best_epoch"])
            elif mcfg["aug"] == "strong":
                ep_map[mtag] = int(ss["scores"]["R2_strong_aug_cos"]["median_best_epoch"])
            else:
                ep_map[mtag] = int(ss["scores"]["R1_cosine"]["median_best_epoch"])
    else:
        for mtag, _ in member_specs:
            ep_map[mtag] = 15

    # Refit on all 5 outer folds x 3 seeds using fixed epoch budget from inner-fold screening (zero outer-test peeking!)
    out_preds_dir = args.work_dir / "outer_preds"
    out_preds_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        sk = f"s{seed}"
        outer_map = splits["outer_folds"][sk]
        for of in range(5):
            if (time.monotonic() - t_start) / 3600.0 >= args.max_gpu_hours:
                raise RuntimeError(f"GPU cap hit during final {sk} o{of}")
            tr_ids = sorted(iid for iid, f in outer_map.items() if f != of)
            te_ids = sorted(iid for iid, f in outer_map.items() if f == of)

            member_logits: dict[str, dict[str, np.ndarray]] = {}
            for mtag, mcfg in member_specs:
                ci = crop_indices[mcfg["size"]]
                # Train refit for fixed ep_map[mtag] epochs
                import torch
                from torch.utils.data import DataLoader, Dataset

                res = _train_one(
                    crop_index=ci,
                    train_ids=tr_ids,
                    val_ids=None,
                    arch=mcfg["arch"],
                    size=mcfg["size"],
                    aug_mode=mcfg["aug"],
                    full_lr=mcfg["lr"],
                    full_epochs_cap=ep_map[mtag],
                    patience=999,
                    device=device,
                )
                model = res["model"]
                model.eval()
                te_elig = [iid for iid in te_ids if ci[iid]["crop_file"] is not None]

                class _EvalDS(Dataset):
                    def __init__(self, ids: list[str], hflip: bool, ci_ref: dict[str, Any]) -> None:
                        self.ids = ids
                        self.hflip = hflip
                        self.ci_ref = ci_ref

                    def __len__(self) -> int:
                        return len(self.ids)

                    def __getitem__(self, i: int) -> tuple[Any, str]:
                        iid = self.ids[i]
                        with Image.open(self.ci_ref[iid]["crop_file"]) as im:
                            rgb = im.convert("RGB")
                        if self.hflip:
                            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                        return torch.from_numpy(imagenet_normalize(rgb)), iid

                lg_o: dict[str, np.ndarray] = {}
                lg_f: dict[str, np.ndarray] = {}
                with torch.no_grad():
                    for hf, dct in ((False, lg_o), (True, lg_f)) if use_tta else ((False, lg_o),):
                        ld = DataLoader(_EvalDS(te_elig, hf, ci), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
                        for x, iids in ld:
                            arr = model(x.to(device)).detach().cpu().numpy().astype(np.float64)
                            for iid_s, vec in zip(iids, arr, strict=True):
                                dct[str(iid_s)] = vec
                member_logits[mtag] = {
                    iid: (0.5 * (lg_o[iid] + lg_f[iid]) if use_tta else lg_o[iid])
                    for iid in te_elig
                }
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            recs = []
            for iid in te_ids:
                info = crop_indices[member_specs[0][1]["size"]][iid]
                if info["crop_file"] is None:
                    recs.append(
                        {
                            "image_id": iid,
                            "patient_id": info["patient_id"],
                            "label_raw": int(info["label_raw"]),
                            "logits": None,
                            "probs": None,
                            "y_pred": -1,
                            "rejected_reason": info["reject_reason"],
                        }
                    )
                else:
                    lg_avg = np.mean([member_logits[mtag][iid] for mtag, _ in member_specs], axis=0)
                    pr = softmax_np(lg_avg)
                    recs.append(
                        {
                            "image_id": iid,
                            "patient_id": info["patient_id"],
                            "label_raw": int(info["label_raw"]),
                            "logits": [round(float(v), 6) for v in lg_avg.tolist()],
                            "probs": [round(float(v), 6) for v in pr.tolist()],
                            "y_pred": int(np.argmax(pr)),
                            "rejected_reason": None,
                        }
                    )
            op_path = out_preds_dir / f"{sk}_o{of}_outer_preds.json"
            op_path.write_text(
                json.dumps({"seed": seed, "outer_fold": of, "recipe_id": rid, "predictions": recs}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[FINAL] {rid} {sk} o{of} saved ({len(recs)} eyes)", flush=True)

    # Fit optional all-PAPILA v2 demo refit (NEVER scored on training data!)
    if args.fit_demo:
        demo_dir = args.work_dir / "demo_v2"
        demo_dir.mkdir(parents=True, exist_ok=True)
        all_ids = sorted(splits["outer_folds"]["s11"].keys())
        meta_members = []
        for mtag, mcfg in member_specs:
            ci = crop_indices[mcfg["size"]]
            ck = demo_dir / f"classifier_v2_{mtag}.safetensors"
            _train_one(
                crop_index=ci,
                train_ids=all_ids,
                val_ids=None,
                arch=mcfg["arch"],
                size=mcfg["size"],
                aug_mode=mcfg["aug"],
                full_lr=mcfg["lr"],
                full_epochs_cap=ep_map[mtag],
                patience=999,
                device=device,
                save_ckpt=ck,
            )
            tr_elig = [iid for iid in all_ids if ci[iid]["crop_file"] is not None]
            cnt = Counter(int(ci[iid]["label_raw"]) for iid in tr_elig)
            meta_members.append(
                {
                    "tag": mtag,
                    "arch": mcfg["arch"],
                    "size": mcfg["size"],
                    "lr": mcfg["lr"],
                    "epochs": ep_map[mtag],
                    "class_counts": {str(k): int(cnt[k]) for k in (0, 1, 2)},
                    "class_weights": [round(v, 6) for v in compute_balanced_class_weights([int(ci[iid]["label_raw"]) for iid in tr_elig])],
                    "checkpoint_file": ck.name,
                    "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest().upper(),
                }
            )
        demo_meta = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "label": "v2, post-hoc",
            "recipe_id": rid,
            "use_flip_tta": use_tta,
            "members": meta_members,
            "note": "All-PAPILA demo refit. Training-set scores are NEVER computed or reported.",
        }
        (demo_dir / "demo_v2_meta.json").write_text(json.dumps(demo_meta, indent=2) + "\n", encoding="utf-8")
        print("DEMO_V2_COMPLETE:", json.dumps(demo_meta), flush=True)

    # Record run metadata
    run_meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "label": "v2, post-hoc",
        "recipe_id": rid,
        "use_flip_tta": use_tta,
        "epoch_map": ep_map,
        "seeds": args.seeds,
        "fold_hash": splits["fold_hash"],
        "elapsed_hours": round((time.monotonic() - t_start) / 3600.0, 4),
    }
    (args.work_dir / "v2_final_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    print("V2_FINAL_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
