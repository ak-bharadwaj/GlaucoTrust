"""WP4 Resumable Nested CV runner for Visual Baseline B1 (Master Plan §§5.1, 6, 9; D9, D10).

Strict guarantees:
- Inputs are 384x384 crops produced by the G1-approved localiser (NEVER expert contours).
- Verifies exact WP2 fold_hash and zero patient overlap across all folds before training.
- Runs 5 outer x 3 seeds (11, 22, 33) x (2 lr x 4 inner + 1 refit) = 135 FP32 runs.
- Saves every completed run atomically under <work-dir>/runs/<run_id>.json + .done so runs
  resume cleanly across Kaggle weekly GPU quota boundaries without repeating finished runs.
- NEVER scores outer-test folds here — outer logits are saved for scripts/evaluate_outer.py only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance

from glaucotrust.evaluation.metrics import compute_classification_metrics
from glaucotrust.models.classifier import (
    build_effb0_classifier,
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
    CLASSIFIER_SIZE,
    DEFAULT_CROP_SCALE,
    MIN_DISC_AREA_FRACTION,
    extract_square_crop,
    imagenet_normalize,
)
from glaucotrust.quality.gate import FundusQualityService

EXPECTED_FOLD_HASH = "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95"
OUTER_SEEDS: tuple[int, ...] = (11, 22, 33)
LR_GRID: tuple[float, ...] = (1e-4, 3e-5)
HEAD_EPOCHS = 5
HEAD_LR = 1e-3
FULL_MAX_EPOCHS = 40
FULL_PATIENCE = 8
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 16
TRAINING_SEED = 42


def verify_splits_integrity(splits_path: Path, expected_fold_hash: str = EXPECTED_FOLD_HASH) -> dict[str, Any]:
    """Verify WP2 fold_hash and zero patient overlap across all outer & inner folds."""
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    canonical = json.dumps(
        {"outer_folds": data["outer_folds"], "inner_folds": data["inner_folds"]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    recomputed = hashlib.sha256(canonical).hexdigest().upper()
    if recomputed != data.get("fold_hash") or recomputed != expected_fold_hash:
        raise RuntimeError(
            f"STOP: fold_hash mismatch! expected={expected_fold_hash} file={data.get('fold_hash')} recomputed={recomputed}"
        )
    # Check patient disjointness
    for seed_key, outer in data["outer_folds"].items():
        pat_by_fold: dict[int, set[str]] = {}
        for iid, fidx in outer.items():
            pat = iid[:-2]
            pat_by_fold.setdefault(int(fidx), set()).add(pat)
        keys = sorted(pat_by_fold)
        for i, f1 in enumerate(keys):
            for f2 in keys[i + 1 :]:
                overlap = pat_by_fold[f1] & pat_by_fold[f2]
                if overlap:
                    raise RuntimeError(f"STOP: Patient leak in {seed_key} outer {f1}/{f2}: {sorted(overlap)}")
        for of_str, inner in data["inner_folds"][seed_key].items():
            in_pat: dict[int, set[str]] = {}
            for iid, inf in inner.items():
                in_pat.setdefault(int(inf), set()).add(iid[:-2])
            ikeys = sorted(in_pat)
            for i, f1 in enumerate(ikeys):
                for f2 in ikeys[i + 1 :]:
                    overlap = in_pat[f1] & in_pat[f2]
                    if overlap:
                        raise RuntimeError(f"STOP: Patient leak in {seed_key} outer {of_str} inner {f1}/{f2}: {sorted(overlap)}")
    return data


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def extract_or_load_crops(
    *,
    papila_dir: Path,
    manifest_path: Path,
    localizer_ckpt: Path,
    crops_dir: Path,
    device: str,
) -> dict[str, dict[str, Any]]:
    """Extract 384x384 localiser crops ONCE (never from expert contours) + quality reject check."""
    idx_path = crops_dir / "crop_index.json"
    if idx_path.is_file():
        return json.loads(idx_path.read_text(encoding="utf-8"))

    crops_dir.mkdir(parents=True, exist_ok=True)
    img_files = {
        p.stem.upper(): p
        for p in sorted(papila_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and any(part.lower() == "fundusimages" for part in p.relative_to(papila_dir).parts[:-1])
    }
    if len(img_files) != 488:
        raise RuntimeError(f"Expected 488 PAPILA images, got {len(img_files)}")

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 488:
        raise RuntimeError(f"Expected 488 manifest rows, got {len(rows)}")

    loc_model = build_unet_effb0(classes=1, encoder_weights=None)
    load_safetensors(loc_model, localizer_ckpt, device=device)
    loc_model.to(device)
    loc_svc = UnetDiscLocalizer(
        loc_model,
        device=device,
        crop_scale=DEFAULT_CROP_SCALE,
        mask_threshold=MASK_THRESHOLD,
        min_disc_area_fraction=MIN_DISC_AREA_FRACTION,
    )
    q_svc = FundusQualityService()

    crop_index: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: r["image_id"]):
        iid = row["image_id"]
        with Image.open(img_files[iid]) as im:
            rgb = im.convert("RGB")
        q_res = q_svc.assess(rgb)
        if q_res.status == "reject":
            crop_index[iid] = {
                "image_id": iid,
                "patient_id": row["patient_id"],
                "label_raw": int(row["label_raw"]),
                "quality_status": "reject",
                "quality_reasons": q_res.reasons,
                "localized_ok": False,
                "crop_file": None,
                "reject_reason": "quality_reject",
            }
            continue

        loc_res, _, _ = loc_svc.find_disc(rgb)
        if loc_res.status != "ok" or loc_res.crop_box_xyxy is None:
            crop_index[iid] = {
                "image_id": iid,
                "patient_id": row["patient_id"],
                "label_raw": int(row["label_raw"]),
                "quality_status": q_res.status,
                "quality_reasons": q_res.reasons,
                "localized_ok": False,
                "crop_file": None,
                "reject_reason": "localization_failed",
            }
            continue

        crop_384, _ = extract_square_crop(rgb, loc_res.crop_box_xyxy, out_size=CLASSIFIER_SIZE)
        cpath = crops_dir / f"{iid}.png"
        crop_384.save(cpath, format="PNG")
        crop_index[iid] = {
            "image_id": iid,
            "patient_id": row["patient_id"],
            "label_raw": int(row["label_raw"]),
            "quality_status": q_res.status,
            "quality_reasons": q_res.reasons,
            "localized_ok": True,
            "crop_box_xyxy": list(loc_res.crop_box_xyxy),
            "crop_file": str(cpath),
            "reject_reason": None,
        }

    del loc_model, loc_svc
    atomic_write_json(idx_path, crop_index)
    return crop_index


def _train_single_run(
    *,
    train_ids: list[str],
    val_ids: list[str],
    crop_index: dict[str, dict[str, Any]],
    full_lr: float,
    full_epochs_cap: int,
    use_early_stop: bool,
    device: str,
    save_ckpt_path: Path | None = None,
    seed: int = TRAINING_SEED,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader, Dataset

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Exclude quality-rejected / localisation-failed eyes from gradient training batches ONLY.
    # Validation / outer evaluation keeps EVERY eye under D9!
    eligible_train = [iid for iid in train_ids if crop_index[iid]["crop_file"] is not None]
    train_labels = [crop_index[iid]["label_raw"] for iid in eligible_train]
    class_weights = compute_balanced_class_weights(train_labels, num_classes=3)

    class CropDS(Dataset):
        def __init__(self, ids: list[str], augment: bool) -> None:
            self.ids = ids
            self.augment = augment

        def __len__(self) -> int:
            return len(self.ids)

        def __getitem__(self, idx: int) -> tuple[Any, int, str]:
            iid = self.ids[idx]
            info = crop_index[iid]
            with Image.open(info["crop_file"]) as im:
                rgb = im.convert("RGB")
            if self.augment:
                # Master Plan §5.1 classifier augmentations: hflip, ±10 deg, brightness & contrast ±0.15
                if random.random() < 0.5:
                    rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                angle = random.uniform(-10.0, 10.0)
                rgb = rgb.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
                rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.85, 1.15))
                rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.85, 1.15))
            x = imagenet_normalize(rgb)
            return torch.from_numpy(x), int(info["label_raw"]), iid

    def _seed_worker(wid: int) -> None:
        ws = (torch.initial_seed() + wid) % (2**32)
        random.seed(ws)
        np.random.seed(ws)

    g = torch.Generator()
    g.manual_seed(seed)

    tr_loader = DataLoader(
        CropDS(eligible_train, augment=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=g,
    )
    eval_eligible = [iid for iid in val_ids if crop_index[iid]["crop_file"] is not None]
    va_loader = DataLoader(
        CropDS(eval_eligible, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_effb0_classifier(num_classes=3, pretrained=True).to(device)
    w_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=w_tensor)

    def _predict_all() -> dict[str, dict[str, Any]]:
        model.eval()
        raw_logits: dict[str, list[float]] = {}
        with torch.no_grad():
            for x, _, iids in va_loader:
                x = x.to(device, non_blocking=True)
                out = model(x).detach().cpu().numpy().astype(np.float64)
                for iid_s, lg in zip(iids, out, strict=True):
                    raw_logits[str(iid_s)] = [round(float(v), 6) for v in lg.tolist()]
        preds: dict[str, dict[str, Any]] = {}
        for iid in val_ids:
            info = crop_index[iid]
            if iid in raw_logits:
                lg = raw_logits[iid]
                pr = softmax_np(np.array(lg)).tolist()
                preds[iid] = {
                    "image_id": iid,
                    "patient_id": info["patient_id"],
                    "label_raw": info["label_raw"],
                    "logits": lg,
                    "probs": [round(float(v), 6) for v in pr],
                    "y_pred": int(np.argmax(pr)),
                    "rejected_reason": None,
                }
            else:
                preds[iid] = {
                    "image_id": iid,
                    "patient_id": info["patient_id"],
                    "label_raw": info["label_raw"],
                    "logits": None,
                    "probs": None,
                    "y_pred": -1,
                    "rejected_reason": info["reject_reason"],
                }
        return preds

    def _score_val(preds: dict[str, dict[str, Any]]) -> float:
        yt = np.array([preds[iid]["label_raw"] for iid in val_ids], dtype=np.int64)
        yp = np.array([preds[iid]["y_pred"] for iid in val_ids], dtype=np.int64)
        return float(compute_classification_metrics(yt, yp)["macro_f1"])

    t0 = time.monotonic()

    # Phase 1: Head-only (5 epochs, lr=1e-3)
    set_head_only_trainable(model, head_only=True)
    opt_head = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=HEAD_LR,
        weight_decay=WEIGHT_DECAY,
    )
    for _ in range(HEAD_EPOCHS):
        model.train()
        for x, y, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt_head.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt_head.step()

    # Phase 2: All layers unfrozen (constant lr, no scheduler per D10)
    set_head_only_trainable(model, head_only=False)
    opt_full = torch.optim.AdamW(model.parameters(), lr=full_lr, weight_decay=WEIGHT_DECAY)

    best_f1 = -1.0
    best_epoch = 0
    best_preds: dict[str, dict[str, Any]] = {}
    best_state: dict[str, Any] | None = None
    no_imp = 0
    epochs_run = 0

    for ep in range(1, full_epochs_cap + 1):
        epochs_run = ep
        model.train()
        for x, y, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt_full.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt_full.step()

        if use_early_stop:
            preds = _predict_all()
            f1 = _score_val(preds)
            if f1 > best_f1:
                best_f1 = f1
                best_epoch = ep
                best_preds = preds
                no_imp = 0
                if save_ckpt_path is not None:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
            if no_imp >= FULL_PATIENCE:
                break
        else:
            best_epoch = ep

    if not use_early_stop:
        # Outer refit: run exact median best inner epochs, NEVER touch outer-test for selection!
        best_preds = _predict_all()
        best_f1 = -1.0  # Sentinel: outer test is NEVER scored inside run_cv.py
        if save_ckpt_path is not None:
            save_safetensors(model, save_ckpt_path)
    elif save_ckpt_path is not None and best_state is not None:
        model.load_state_dict(best_state)
        save_safetensors(model, save_ckpt_path)

    elapsed = time.monotonic() - t0
    return {
        "train_eligible_n": len(eligible_train),
        "train_class_counts": dict(sorted(Counter(str(x) for x in train_labels).items())),
        "class_weights": [round(w, 6) for w in class_weights],
        "full_lr": full_lr,
        "head_epochs": HEAD_EPOCHS,
        "full_epochs_cap": full_epochs_cap,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "val_macro_f1": round(best_f1, 6) if use_early_stop else None,
        "elapsed_seconds": round(elapsed, 2),
        "predictions": [best_preds[iid] for iid in val_ids],
        "checkpoint_sha256": hashlib.sha256(save_ckpt_path.read_bytes()).hexdigest().upper()
        if (save_ckpt_path is not None and save_ckpt_path.is_file())
        else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP4 resumable 135-run B1 nested CV.")
    parser.add_argument("--papila-dir", type=Path, required=True)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--localizer-checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--crops-dir", type=Path, default=Path("/tmp/papila_loc_crops_384"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(OUTER_SEEDS))
    parser.add_argument("--outer-folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-gpu-hours", type=float, default=9.0)
    parser.add_argument("--rerun-check", action="store_true", help="Re-run s11 outer fold 0 refit for D10 reproducibility delta.")
    args = parser.parse_args(argv)

    import torch

    splits = verify_splits_integrity(args.splits_json)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    crop_index = extract_or_load_crops(
        papila_dir=args.papila_dir,
        manifest_path=args.manifest_csv,
        localizer_ckpt=args.localizer_checkpoint,
        crops_dir=args.crops_dir,
        device=device,
    )
    n_rejected = sum(1 for v in crop_index.values() if v["crop_file"] is None)
    print(f"CROPS_READY: total={len(crop_index)} rejected_or_loc_fail={n_rejected}", flush=True)

    runs_dir = args.work_dir / "runs"
    outer_preds_dir = args.work_dir / "outer_preds"
    oof_dir = args.work_dir / "inner_oof"
    ckpt_dir = args.work_dir / "checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    outer_preds_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_session = time.monotonic()
    completed_this_session = 0
    skipped_already_done = 0

    for seed in args.seeds:
        seed_key = f"s{seed}"
        outer_assign: dict[str, int] = splits["outer_folds"][seed_key]
        for of in args.outer_folds:
            of_str = str(of)
            outer_train_ids = sorted(iid for iid, f in outer_assign.items() if int(f) != of)
            outer_test_ids = sorted(iid for iid, f in outer_assign.items() if int(f) == of)
            inner_assign: dict[str, int] = splits["inner_folds"][seed_key][of_str]

            # 1. Run 2 LRs x 4 inner folds (8 runs)
            lr_inner_results: dict[float, list[dict[str, Any]]] = {}
            for lr in LR_GRID:
                lr_tag = f"{lr:.0e}".replace("-0", "-")
                lr_inner_results[lr] = []
                for inf in range(4):
                    run_id = f"{seed_key}_o{of}_lr{lr_tag}_i{inf}"
                    out_json = runs_dir / f"{run_id}.json"
                    done_flag = runs_dir / f"{run_id}.done"
                    if done_flag.is_file() and out_json.is_file():
                        lr_inner_results[lr].append(json.loads(out_json.read_text(encoding="utf-8")))
                        skipped_already_done += 1
                        continue
                    if (time.monotonic() - t_session) / 3600.0 >= args.max_gpu_hours:
                        print(f"STOP_TIME_CAP: Completed {completed_this_session} runs this session; safe to resume.", flush=True)
                        return 0
                    in_tr = sorted(iid for iid, f in inner_assign.items() if int(f) != inf)
                    in_va = sorted(iid for iid, f in inner_assign.items() if int(f) == inf)
                    res = _train_single_run(
                        train_ids=in_tr,
                        val_ids=in_va,
                        crop_index=crop_index,
                        full_lr=lr,
                        full_epochs_cap=FULL_MAX_EPOCHS,
                        use_early_stop=True,
                        device=device,
                    )
                    res["run_id"] = run_id
                    res["seed"] = seed
                    res["outer_fold"] = of
                    res["inner_fold"] = inf
                    res["kind"] = "inner"
                    atomic_write_json(out_json, res)
                    done_flag.write_text("ok\n", encoding="utf-8")
                    lr_inner_results[lr].append(res)
                    completed_this_session += 1
                    print(f"[DONE] {run_id} best_ep={res['best_epoch']} val_macro_f1={res['val_macro_f1']} ({res['elapsed_seconds']}s)", flush=True)

            # 2. Select LR by highest mean inner macro-F1 across 4 inner folds (D10)
            mean_f1_by_lr = {
                lr: float(np.mean([r["val_macro_f1"] for r in rs])) for lr, rs in lr_inner_results.items()
            }
            selected_lr = max(LR_GRID, key=lambda lr: (mean_f1_by_lr[lr], -lr))
            selected_runs = lr_inner_results[selected_lr]
            median_epochs = max(1, int(round(statistics.median([r["best_epoch"] for r in selected_runs]))))

            # Save combined inner-OOF logits strictly for WP7 fusion
            oof_preds = [p for r in selected_runs for p in r["predictions"]]
            atomic_write_json(
                oof_dir / f"{seed_key}_o{of}_inner_oof.json",
                {
                    "seed": seed,
                    "outer_fold": of,
                    "selected_lr": selected_lr,
                    "mean_inner_macro_f1_by_lr": {str(k): round(v, 6) for k, v in mean_f1_by_lr.items()},
                    "median_best_inner_epochs": median_epochs,
                    "inner_best_epochs": [r["best_epoch"] for r in selected_runs],
                    "predictions": sorted(oof_preds, key=lambda x: x["image_id"]),
                },
            )

            # 3. Refit on ALL outer-train for median_best_inner_epochs (save outer-test logits; NEVER score!)
            refit_id = f"{seed_key}_o{of}_refit"
            refit_json = runs_dir / f"{refit_id}.json"
            refit_done = runs_dir / f"{refit_id}.done"
            if refit_done.is_file() and refit_json.is_file():
                skipped_already_done += 1
                continue
            if (time.monotonic() - t_session) / 3600.0 >= args.max_gpu_hours:
                print(f"STOP_TIME_CAP: Completed {completed_this_session} runs this session; safe to resume.", flush=True)
                return 0
            ckpt_path = ckpt_dir / f"{refit_id}.safetensors"
            res = _train_single_run(
                train_ids=outer_train_ids,
                val_ids=outer_test_ids,
                crop_index=crop_index,
                full_lr=selected_lr,
                full_epochs_cap=median_epochs,
                use_early_stop=False,
                device=device,
                save_ckpt_path=ckpt_path,
            )
            res["run_id"] = refit_id
            res["seed"] = seed
            res["outer_fold"] = of
            res["kind"] = "outer_refit"
            res["selected_lr"] = selected_lr
            res["mean_inner_macro_f1_by_lr"] = {str(k): round(v, 6) for k, v in mean_f1_by_lr.items()}
            res["median_best_inner_epochs"] = median_epochs
            atomic_write_json(refit_json, res)
            atomic_write_json(
                outer_preds_dir / f"{seed_key}_o{of}_outer_preds.json",
                {
                    "seed": seed,
                    "outer_fold": of,
                    "run_id": refit_id,
                    "selected_lr": selected_lr,
                    "median_best_inner_epochs": median_epochs,
                    "checkpoint_sha256": res["checkpoint_sha256"],
                    "predictions": res["predictions"],
                },
            )
            refit_done.write_text("ok\n", encoding="utf-8")
            completed_this_session += 1
            print(f"[DONE] {refit_id} lr={selected_lr} epochs={median_epochs} ({res['elapsed_seconds']}s)", flush=True)

    # Optional D10 reproducibility rerun check (s11 outer fold 0 refit)
    if args.rerun_check:
        base_refit = json.loads((runs_dir / "s11_o0_refit.json").read_text(encoding="utf-8"))
        outer_assign = splits["outer_folds"]["s11"]
        tr_ids = sorted(iid for iid, f in outer_assign.items() if int(f) != 0)
        te_ids = sorted(iid for iid, f in outer_assign.items() if int(f) == 0)
        rr = _train_single_run(
            train_ids=tr_ids,
            val_ids=te_ids,
            crop_index=crop_index,
            full_lr=float(base_refit["selected_lr"]),
            full_epochs_cap=int(base_refit["median_best_inner_epochs"]),
            use_early_stop=False,
            device=device,
        )
        diffs = []
        base_by_id = {p["image_id"]: p for p in base_refit["predictions"]}
        for p in rr["predictions"]:
            b = base_by_id[p["image_id"]]
            if p["logits"] is not None and b["logits"] is not None:
                diffs.append(float(np.max(np.abs(np.array(p["logits"]) - np.array(b["logits"])))))
        atomic_write_json(
            args.work_dir / "rerun_check_s11_o0.json",
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "run_a_id": "s11_o0_refit",
                "run_b_id": "s11_o0_refit_rerun",
                "lr": base_refit["selected_lr"],
                "epochs": base_refit["median_best_inner_epochs"],
                "max_abs_logit_diff": round(max(diffs), 6) if diffs else 0.0,
                "mean_abs_logit_diff": round(float(np.mean(diffs)), 6) if diffs else 0.0,
            },
        )
        print(f"RERUN_CHECK_MAX_LOGIT_DIFF={max(diffs) if diffs else 0.0:.6f}", flush=True)

    print(
        json.dumps(
            {
                "status": "SESSION_COMPLETE",
                "completed_this_session": completed_this_session,
                "skipped_already_done": skipped_already_done,
                "elapsed_hours": round((time.monotonic() - t_session) / 3600.0, 4),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
