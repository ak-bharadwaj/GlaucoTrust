"""WP8 R2 raw-image corruptions, Grad-CAM verification, & WP9 all-PAPILA B1 demo refit (§§5.4, 5.5, 6, 7; D13, D14, D23).

Strict guarantees:
- R2 corruptions are applied to RAW images BEFORE the quality gate and localiser (D13).
- R2 uses fold-matched held-out outer-test checkpoints (s11_o{0..4}_refit.safetensors) — ZERO in-sample leakage.
- Grad-CAM runs on conv_head of timm efficientnet_b0 and records verification metadata ONLY (no patient images saved).
- Demo B1 refit trains on all localized PAPILA eyes using most-frequent LR and median epochs across 15 runs;
  NEVER reports scores of the demo model on its training data (Master Plan §7).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from glaucotrust.evaluation.metrics import compute_classification_metrics
from glaucotrust.explain.gradcam import EfficientNetGradCamExplainer
from glaucotrust.models.classifier import (
    build_effb0_classifier,
    compute_balanced_class_weights,
    set_head_only_trainable,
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
from glaucotrust.quality.gate import FundusQualityService, fit_review_bounds


def apply_r2_corruption(img: Image.Image, kind: str, level: float) -> Image.Image:
    """Apply raw-image corruption BEFORE quality gate & localiser (Master Plan §6 R2, D13)."""
    rgb = img.convert("RGB")
    if kind == "clean":
        return rgb
    if kind == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=float(level)))
    if kind == "brightness":
        return ImageEnhance.Brightness(rgb).enhance(float(level))
    if kind == "contrast":
        return ImageEnhance.Contrast(rgb).enhance(float(level))
    if kind == "jpeg":
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=int(level))
        buf.seek(0)
        with Image.open(buf) as dec:
            return dec.convert("RGB")
    raise ValueError(f"Unknown R2 corruption: {kind}")


R2_CONDITIONS: list[tuple[str, str, float]] = [
    ("clean", "clean", 0.0),
    ("blur_sigma_1", "blur", 1.0),
    ("blur_sigma_2", "blur", 2.0),
    ("blur_sigma_4", "blur", 4.0),
    ("brightness_0.6", "brightness", 0.6),
    ("brightness_0.8", "brightness", 0.8),
    ("brightness_1.2", "brightness", 1.2),
    ("brightness_1.4", "brightness", 1.4),
    ("contrast_0.6", "contrast", 0.6),
    ("contrast_0.8", "contrast", 0.8),
    ("contrast_1.2", "contrast", 1.2),
    ("contrast_1.4", "contrast", 1.4),
    ("jpeg_q70", "jpeg", 70.0),
    ("jpeg_q50", "jpeg", 50.0),
    ("jpeg_q30", "jpeg", 30.0),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def _softmax_row(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(float(temp), 1e-6)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WP8 R2 corruptions, Grad-CAM check, and WP9 B1 demo refit.")
    parser.add_argument("--papila-dir", type=Path, required=True)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--localizer-checkpoint", type=Path, required=True)
    parser.add_argument("--s11-checkpoints-dir", type=Path, required=True)
    parser.add_argument("--selected-lr", type=float, required=True)
    parser.add_argument("--median-epochs", type=int, required=True)
    parser.add_argument("--visual-temperature", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    import csv

    import torch
    from torch.utils.data import DataLoader, Dataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load manifest & splits (verify exact outer fold assignments for s11)
    with args.manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        manifest_rows = [r for r in csv.DictReader(fh) if r["dataset_id"] == "papila"]
    splits_data = json.loads(args.splits_json.read_text(encoding="utf-8"))
    s11_outer_by_pat: dict[str, int] = {
        pid: int(f) for pid, f in splits_data["seeds"]["11"]["outer_folds"].items()
    }

    img_files = {
        p.stem.upper(): p
        for p in sorted(args.papila_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and any(part.lower() == "fundusimages" for part in p.relative_to(args.papila_dir).parts[:-1])
    }
    if len(img_files) != 488:
        raise RuntimeError(f"Expected 488 PAPILA images, got {len(img_files)}")

    # Load localiser + 5 fold-matched s11 refit classifiers
    loc_m = build_unet_effb0(classes=1, encoder_weights=None)
    load_safetensors(loc_m, args.localizer_checkpoint, device=device)
    loc_m.to(device).eval()
    loc_svc = UnetDiscLocalizer(
        loc_m,
        device=device,
        crop_scale=DEFAULT_CROP_SCALE,
        mask_threshold=MASK_THRESHOLD,
        min_disc_area_fraction=MIN_DISC_AREA_FRACTION,
    )

    fold_models: dict[int, Any] = {}
    for of in range(5):
        cm = build_effb0_classifier(num_classes=3, pretrained=False)
        cp = args.s11_checkpoints_dir / f"s11_o{of}_refit.safetensors"
        load_safetensors(cm, cp, device=device)
        cm.to(device).eval()
        fold_models[of] = cm

    # Fit quality review bounds on clean PAPILA images (for reporting review_rate under R2)
    clean_imgs_meta: list[tuple[str, str, int, int, Path]] = []
    for mr in sorted(manifest_rows, key=lambda x: x["image_id"]):
        iid = mr["image_id"]
        pid = mr["patient_id"]
        y = int(mr["label_raw"])
        of = s11_outer_by_pat[pid]
        clean_imgs_meta.append((iid, pid, y, of, img_files[iid]))

    clean_pil_for_bounds = []
    for _, _, _, _, ipath in clean_imgs_meta:
        with Image.open(ipath) as im:
            clean_pil_for_bounds.append(im.convert("RGB"))
    review_bounds = fit_review_bounds(clean_pil_for_bounds)
    del clean_pil_for_bounds

    q_svc = FundusQualityService(
        config=FundusQualityService().config.model_copy(update=review_bounds),
        min_short_side_px=512,
    )

    # Run all 15 R2 conditions on all 488 eyes (strictly held-out s11 fold model per eye!)
    r2_results: list[dict[str, Any]] = []
    for cname, kind, level in R2_CONDITIONS:
        yt_list, yp_list, pr_list = [], [], []
        n_q_reject = n_q_review = n_loc_fail = 0
        for _iid, _pid, y, of, ipath in clean_imgs_meta:
            with Image.open(ipath) as im:
                corrupted = apply_r2_corruption(im, kind, level)
            q_res = q_svc.assess(corrupted)
            if q_res.status == "reject":
                n_q_reject += 1
                yt_list.append(y)
                yp_list.append(-1)
                pr_list.append([np.nan, np.nan, np.nan])
                continue
            if q_res.status == "review":
                n_q_review += 1
            loc_res, _c512, _tfs = loc_svc.find_disc(corrupted)
            if loc_res.status != "ok" or loc_res.crop_box_xyxy is None:
                n_loc_fail += 1
                yt_list.append(y)
                yp_list.append(-1)
                pr_list.append([np.nan, np.nan, np.nan])
                continue
            c384, _ = extract_square_crop(corrupted, loc_res.crop_box_xyxy, out_size=CLASSIFIER_SIZE)
            x = torch.from_numpy(imagenet_normalize(c384)).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = fold_models[of](x)[0].detach().cpu().numpy().astype(np.float64)
            probs = _softmax_row(logits, args.visual_temperature)
            yt_list.append(y)
            yp_list.append(int(np.argmax(probs)))
            pr_list.append(probs.tolist())

        mm = compute_classification_metrics(
            np.array(yt_list, dtype=np.int64),
            np.array(yp_list, dtype=np.int64),
            np.array(pr_list, dtype=np.float64),
        )
        entry = {
            "condition": cname,
            "kind": kind,
            "level": level,
            "n_total": len(clean_imgs_meta),
            "n_quality_reject": n_q_reject,
            "n_quality_review": n_q_review,
            "n_localization_failed": n_loc_fail,
            "reject_or_loc_fail_rate": round((n_q_reject + n_loc_fail) / float(len(clean_imgs_meta)), 6),
            "review_rate": round(n_q_review / float(len(clean_imgs_meta)), 6),
            "macro_f1": mm["macro_f1"],
            "balanced_accuracy": mm["balanced_accuracy"],
            "suspect_recall": mm["suspect_recall"],
            "aurc": mm["aurc"],
            "ece_10bin": mm["ece_10bin"],
            "brier": mm["brier"],
            "n_excluded_no_probs": mm["n_excluded_no_probs"],
        }
        r2_results.append(entry)
        print(json.dumps(entry), flush=True)

    r2_payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "task": "wp8_r2_raw_image_corruptions",
        "source_checkpoints": "s11_o{0..4}_refit.safetensors (held-out outer-test per eye)",
        "visual_temperature": args.visual_temperature,
        "localizer_checkpoint_sha256": _sha256_file(args.localizer_checkpoint),
        "conditions": r2_results,
    }
    (args.output_dir / "r2_corruptions.json").write_text(json.dumps(r2_payload, indent=2) + "\n", encoding="utf-8")

    # Verify real Grad-CAM on conv_head (metadata only — no patient images saved!)
    sample_id, _spid, _sy, sof, spath = clean_imgs_meta[0]
    with Image.open(spath) as im:
        s_rgb = im.convert("RGB")
    s_loc, _, _ = loc_svc.find_disc(s_rgb)
    assert s_loc.status == "ok" and s_loc.crop_box_xyxy is not None
    s_crop, _ = extract_square_crop(s_rgb, s_loc.crop_box_xyxy, out_size=CLASSIFIER_SIZE)
    expl = EfficientNetGradCamExplainer(fold_models[sof], device=device)
    cam_png, layer_name = expl.gradcam(s_crop, 0)
    gradcam_meta = {
        "verified": True,
        "target_layer": layer_name,
        "sample_png_bytes": len(cam_png),
        "png_magic_ok": cam_png.startswith(b"\x89PNG\r\n\x1a\n"),
        "note": "Explains visual encoder conv_head logit only; patient image not saved or committed.",
    }
    (args.output_dir / "gradcam_check.json").write_text(json.dumps(gradcam_meta, indent=2) + "\n", encoding="utf-8")
    print("GRADCAM_CHECK:", json.dumps(gradcam_meta), flush=True)

    # WP9 Demo Refit on ALL localized PAPILA eyes (NEVER scored on its training data! Master Plan §7)
    demo_crops_dir = Path("/tmp/demo_crops_384")
    demo_crops_dir.mkdir(parents=True, exist_ok=True)
    demo_items: list[tuple[Path, int]] = []
    n_demo_unloc = 0
    for iid, _pid, y, _of, ipath in clean_imgs_meta:
        with Image.open(ipath) as im:
            rgb = im.convert("RGB")
        l_res, _, _ = loc_svc.find_disc(rgb)
        if l_res.status != "ok" or l_res.crop_box_xyxy is None:
            n_demo_unloc += 1
            continue
        c384, _ = extract_square_crop(rgb, l_res.crop_box_xyxy, out_size=CLASSIFIER_SIZE)
        cf = demo_crops_dir / f"{iid}.png"
        c384.save(cf, format="PNG")
        demo_items.append((cf, y))

    class DemoDS(Dataset):
        def __len__(self) -> int:
            return len(demo_items)

        def __getitem__(self, idx: int) -> tuple[Any, int]:
            cf, y = demo_items[idx]
            with Image.open(cf) as im:
                rgb = im.convert("RGB")
            if random.random() < 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            rgb = rgb.rotate(random.uniform(-10.0, 10.0), resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
            rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.85, 1.15))
            rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.85, 1.15))
            return torch.from_numpy(imagenet_normalize(rgb)), int(y)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    cnt = Counter(y for _, y in demo_items)
    c_weights = compute_balanced_class_weights({0: cnt[0], 1: cnt[1], 2: cnt[2]})
    g = torch.Generator()
    g.manual_seed(42)
    loader = DataLoader(DemoDS(), batch_size=16, shuffle=True, num_workers=2, generator=g)

    demo_model = build_effb0_classifier(num_classes=3, pretrained=True).to(device)
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(c_weights, dtype=torch.float32, device=device))

    set_head_only_trainable(demo_model, head_only=True)
    opt_h = torch.optim.AdamW([p for p in demo_model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    for _ in range(5):
        demo_model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt_h.zero_grad(set_to_none=True)
            crit(demo_model(x), y).backward()
            opt_h.step()

    set_head_only_trainable(demo_model, head_only=False)
    opt_f = torch.optim.AdamW(demo_model.parameters(), lr=args.selected_lr, weight_decay=1e-4)
    for _ in range(args.median_epochs):
        demo_model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt_f.zero_grad(set_to_none=True)
            crit(demo_model(x), y).backward()
            opt_f.step()

    demo_ckpt = args.output_dir / "classifier.safetensors"
    save_safetensors(demo_model, demo_ckpt)
    demo_meta = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "task": "wp9_all_papila_b1_demo_refit",
        "bundle_model_path": "B1",
        "n_train_eyes": len(demo_items),
        "n_unlocalized_skipped": n_demo_unloc,
        "class_counts": {str(k): int(cnt[k]) for k in (0, 1, 2)},
        "class_weights": [round(float(v), 6) for v in c_weights],
        "head_epochs": 5,
        "full_lr": args.selected_lr,
        "full_epochs": args.median_epochs,
        "review_bounds_p01_p99": review_bounds,
        "checkpoint_sha256": _sha256_file(demo_ckpt),
        "note": "Demo refit on all localized PAPILA eyes. Training-set scores are NEVER computed or reported (§7).",
    }
    (args.output_dir / "demo_refit_meta.json").write_text(json.dumps(demo_meta, indent=2) + "\n", encoding="utf-8")
    print("DEMO_REFIT_COMPLETE:", json.dumps(demo_meta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
