"""WP5 Chákṣu-only 2-channel disc/cup segmenter trainer (Master Plan §5.1, D4, D11, D20).

Strict guarantees:
- ZERO PAPILA paths allowed in train or validation lists (§2 Rule 4, D4, §11).
- Ground-truth Chákṣu disc crops with scale in [2.5, 3.5] and shift up to +-10% disc diameter.
- Photometric/flip/rotation recipe fixed BEFORE S0 evaluation (never tuned on PAPILA).
- Loss: 0.5 * soft_dice(eps=1e-6) + 0.5 * bce across [disc, cup].
- AdamW lr=3e-4, weight_decay=1e-4, batch_size=8, max_epochs=100, patience=15, seed=42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.models.segmentation import (
    DICE_EPS,
    MASK_THRESHOLD,
    build_unet_effb0,
    save_safetensors,
    soft_dice_bce_loss,
)
from glaucotrust.preprocessing.augment import apply_photometric_transform
from glaucotrust.preprocessing.geometry import (
    SEGMENTER_SIZE,
    binary_dice_and_iou,
    compute_disc_bbox_and_crop,
    extract_square_crop,
    extract_square_mask_crop,
    imagenet_normalize,
)


def _load_chaksu_binary_mask(path: Path, *, expected_fg: int = 255, is_disc: bool = True) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        if arr.shape[2] >= 3 and np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 0], arr[:, :, 2]):
            arr2 = arr[:, :, 0]
        else:
            raise ValueError(f"Non-grayscale mask RGB channels in {path}: shape={arr.shape}")
    elif arr.ndim == 2:
        arr2 = arr
    else:
        raise ValueError(f"Unexpected mask ndim in {path}: shape={arr.shape}")

    lo, hi = int(arr2.min()), int(arr2.max())
    if lo != 0 or hi != 255:
        raise ValueError(f"Unexpected mask range [{lo}, {hi}] in {path}")
    mask = (arr2 > 127).astype(np.uint8) if expected_fg == 255 else (arr2 <= 127).astype(np.uint8)
    fg_frac = float(mask.mean())
    min_f, max_f = (0.002, 0.15) if is_disc else (0.0002, 0.10)
    if not (min_f <= fg_frac <= max_f):
        raise ValueError(f"Suspicious mask fg_frac={fg_frac:.5f} in {path}")
    return mask


def _assert_no_papila(items: list[dict[str, Any]]) -> None:
    for it in items:
        for k in ("image_path", "disc_mask_path", "cup_mask_path", "image_id"):
            val = str(it.get(k, "")).lower()
            if "papila" in val or "ret0" in val or "ret1" in val or "ret2" in val:
                raise RuntimeError(f"STOP: Forbidden PAPILA-like path in segmenter training list: {it}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train WP5 2-channel disc/cup segmenter on Chákṣu v2 STAPLE.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-fg", type=int, default=255)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-hours", type=float, default=4.0)
    args = parser.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader, Dataset

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    split_data = json.loads(args.split_json.read_text(encoding="utf-8"))
    roles: dict[str, str] = split_data["roles"]
    meta: dict[str, dict[str, Any]] = split_data["rows_meta"]

    train_items = [{"image_id": iid, **meta[iid]} for iid, r in sorted(roles.items()) if r == "ext_seg_train"]
    val_items = [{"image_id": iid, **meta[iid]} for iid, r in sorted(roles.items()) if r == "ext_seg_val"]
    _assert_no_papila(train_items)
    _assert_no_papila(val_items)

    # Pre-cache a deterministic 4.5x ROI crop in /tmp so random [2.5, 3.5] scale + ±10% shift
    # samples instantaneously from memory/SSD without re-decoding full 8 MP PNG/JPGs each epoch!
    cache_dir = Path("/tmp/chaksu_seg_roi_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    roi_meta: dict[str, dict[str, Any]] = {}
    for item in train_items + val_items:
        iid = item["image_id"]
        disc_bin = _load_chaksu_binary_mask(args.data_root / item["disc_mask_path"], expected_fg=args.expected_fg, is_disc=True)
        cup_bin = _load_chaksu_binary_mask(args.data_root / item["cup_mask_path"], expected_fg=args.expected_fg, is_disc=False)
        ok, dbox, _, _ = compute_disc_bbox_and_crop(disc_bin, crop_scale=3.0, min_disc_area_fraction=0.001)
        if not ok or dbox is None:
            raise RuntimeError(f"GT disc mask failed area rule for {iid}")
        # Fixed 4.5x base ROI box covers scale 3.5 + 10% shift safely with black padding if near border
        _, _, roi_box, _ = compute_disc_bbox_and_crop(disc_bin, crop_scale=4.5, min_disc_area_fraction=0.001)
        assert roi_box is not None
        roi_size = 768
        ic = cache_dir / f"{iid}_img.png"
        dc = cache_dir / f"{iid}_disc.png"
        cc = cache_dir / f"{iid}_cup.png"
        if not ic.exists():
            with Image.open(args.data_root / item["image_path"]) as im:
                roi_im, _ = extract_square_crop(im, roi_box, out_size=roi_size)
                roi_im.save(ic, format="PNG")
        if not dc.exists():
            Image.fromarray(extract_square_mask_crop(disc_bin, roi_box, out_size=roi_size) * 255, mode="L").save(dc, format="PNG")
        if not cc.exists():
            Image.fromarray(extract_square_mask_crop(cup_bin, roi_box, out_size=roi_size) * 255, mode="L").save(cc, format="PNG")
        roi_meta[iid] = {"roi_size": roi_size, "roi_scale": 4.5}

    class CachedSegDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]], is_train: bool) -> None:
            self.items = items
            self.is_train = is_train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[Any, Any, str, str]:
            it = self.items[idx]
            iid = it["image_id"]
            cam = it["camera"]
            with Image.open(cache_dir / f"{iid}_img.png") as im:
                roi_im = im.convert("RGB")
            with Image.open(cache_dir / f"{iid}_disc.png") as dm:
                disc = (np.asarray(dm, dtype=np.uint8) > 0).astype(np.uint8)
            with Image.open(cache_dir / f"{iid}_cup.png") as cm:
                cup = (np.asarray(cm, dtype=np.uint8) > 0).astype(np.uint8)

            # In roi_size (768) space, disc diameter ≈ 768 / 4.5 = 170.67 px
            roi_size = roi_im.size[0]
            diam_px = roi_size / 4.5

            if self.is_train:
                crop_scale = random.uniform(2.5, 3.5)
                shift_x = random.uniform(-0.10, 0.10) * diam_px
                shift_y = random.uniform(-0.10, 0.10) * diam_px
                hflip = random.random() < 0.5
                angle = random.uniform(-15.0, 15.0)
            else:
                crop_scale = 3.0
                shift_x = 0.0
                shift_y = 0.0
                hflip = False
                angle = 0.0

            side = max(1, int(round(diam_px * crop_scale)))
            cx = roi_size / 2.0 + shift_x
            cy = roi_size / 2.0 + shift_y
            cx0 = int(round(cx - side / 2.0))
            cy0 = int(round(cy - side / 2.0))
            crop_box = (cx0, cy0, cx0 + side, cy0 + side)

            crop_im, _ = extract_square_crop(roi_im, crop_box, out_size=SEGMENTER_SIZE)
            disc_c = extract_square_mask_crop(disc, crop_box, out_size=SEGMENTER_SIZE)
            cup_c = extract_square_mask_crop(cup, crop_box, out_size=SEGMENTER_SIZE)

            if self.is_train:
                if hflip:
                    crop_im = crop_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    disc_c = np.fliplr(disc_c).copy()
                    cup_c = np.fliplr(cup_c).copy()
                # Rotate image & both masks identically around crop center
                crop_im = crop_im.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
                disc_c = (
                    np.asarray(
                        Image.fromarray(disc_c * 255, mode="L").rotate(
                            angle, resample=Image.Resampling.NEAREST, fillcolor=0
                        ),
                        dtype=np.uint8,
                    )
                    > 0
                ).astype(np.uint8)
                cup_c = (
                    np.asarray(
                        Image.fromarray(cup_c * 255, mode="L").rotate(
                            angle, resample=Image.Resampling.NEAREST, fillcolor=0
                        ),
                        dtype=np.uint8,
                    )
                    > 0
                ).astype(np.uint8)
                # Fixed cross-camera photometric jitter (fixed before S0; never tuned on PAPILA)
                crop_im = apply_photometric_transform(
                    crop_im,
                    brightness_factor=random.uniform(0.7, 1.3),
                    contrast_factor=random.uniform(0.7, 1.3),
                    gamma=random.uniform(0.7, 1.5),
                    hue_shift_frac=random.uniform(-0.04, 0.04),
                    saturation_factor=random.uniform(0.8, 1.2),
                    blur_sigma=random.uniform(0.2, 1.2) if random.random() < 0.5 else None,
                )

            x = imagenet_normalize(crop_im)
            y = np.stack([disc_c, cup_c], axis=0).astype(np.float32)
            return torch.from_numpy(x), torch.from_numpy(y), iid, cam

    def _seed_worker(worker_id: int) -> None:
        ws = (torch.initial_seed() + worker_id) % (2**32)
        random.seed(ws)
        np.random.seed(ws)

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        CachedSegDataset(train_items, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        CachedSegDataset(val_items, is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet_effb0(classes=2, encoder_weights="imagenet").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    cfg = {
        "task": "wp5_disc_cup_segmenter",
        "dataset": "chaksu-v2",
        "mask_source": "STAPLE",
        "expected_fg_value": args.expected_fg,
        "split_hash": split_data["summary"]["split_hash"],
        "train_n": len(train_items),
        "val_n": len(val_items),
        "input_size": SEGMENTER_SIZE,
        "train_crop_scale": [2.5, 3.5],
        "train_crop_shift_frac": 0.10,
        "val_crop_scale": 3.0,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "seed": args.seed,
        "loss": f"0.5*soft_dice(eps={DICE_EPS})+0.5*bce",
        "encoder": "efficientnet-b0 (imagenet)",
        "architecture": "smp.Unet",
        "classes": ["disc", "cup"],
        "d4_strict_no_g3_retry": True,
        "papila_paths_in_train_or_val": 0,
    }
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest().upper()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "segmenter.safetensors"

    best_score = -1.0
    best_epoch = 0
    best_stats: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    t_start = time.monotonic()

    for epoch in range(1, args.max_epochs + 1):
        t_ep = time.monotonic()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for x, y, _, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = soft_dice_bce_loss(logits, y)
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        tr_loss = tr_loss_sum / max(tr_n, 1)

        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        d_scores: list[float] = []
        c_scores: list[float] = []
        cam_d: dict[str, list[float]] = defaultdict(list)
        cam_c: dict[str, list[float]] = defaultdict(list)
        with torch.no_grad():
            for x, y, _, cams in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                logits = model(x)
                loss = soft_dice_bce_loss(logits, y)
                bs = x.size(0)
                va_loss_sum += float(loss.item()) * bs
                va_n += bs
                preds = (torch.sigmoid(logits) >= MASK_THRESHOLD).cpu().numpy()
                targs = y.cpu().numpy()
                for p_pair, t_pair, cam in zip(preds, targs, cams, strict=True):
                    dd, _ = binary_dice_and_iou(p_pair[0], t_pair[0])
                    cc, _ = binary_dice_and_iou(p_pair[1], t_pair[1])
                    d_scores.append(dd)
                    c_scores.append(cc)
                    cam_d[str(cam)].append(dd)
                    cam_c[str(cam)].append(cc)

        va_loss = va_loss_sum / max(va_n, 1)
        disc_mean = float(np.mean(d_scores))
        cup_mean = float(np.mean(c_scores))
        combined = 0.5 * (disc_mean + cup_mean)
        per_cam = {
            cam: {
                "disc_dice": round(float(np.mean(cam_d[cam])), 5),
                "cup_dice": round(float(np.mean(cam_c[cam])), 5),
            }
            for cam in sorted(cam_d.keys())
        }
        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "val_disc_dice": round(disc_mean, 5),
            "val_cup_dice": round(cup_mean, 5),
            "val_mean_dice": round(combined, 5),
            "val_by_camera": per_cam,
            "epoch_seconds": round(time.monotonic() - t_ep, 2),
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)

        if combined > best_score:
            best_score = combined
            best_epoch = epoch
            best_stats = {
                "val_disc_dice": round(disc_mean, 5),
                "val_cup_dice": round(cup_mean, 5),
                "val_mean_dice": round(combined, 5),
                "val_by_camera": per_cam,
            }
            epochs_no_improve = 0
            save_safetensors(model, ckpt_path)
        else:
            epochs_no_improve += 1

        elapsed_h = (time.monotonic() - t_start) / 3600.0
        if elapsed_h >= args.max_train_hours:
            print(f"STOP: Elapsed {elapsed_h:.3f}h reached {args.max_train_hours}h cap.", flush=True)
            break
        if epochs_no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (best={best_epoch}, mean_dice={best_score:.5f})", flush=True)
            break

    total_sec = time.monotonic() - t_start
    metrics = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config": cfg,
        "config_hash": config_hash,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val": best_stats,
        "total_train_seconds": round(total_sec, 2),
        "total_train_hours": round(total_sec / 3600.0, 4),
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest().upper(),
        "history": history,
    }
    (args.output_dir / "segmenter_train_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
