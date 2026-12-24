"""Train WP3 disc localiser (U-Net EfficientNet-B0) on Chákṣu v2 STAPLE masks.

Authoritative references:
- docs/GlaucoTrust Master Plan.md §2 Rule 4, §5.1, §9 (WP3), §11
- docs/DECISIONS.md D4, D11 §A, D20

Strict safeguards:
- Asserts ZERO 'papila' paths appear in train or validation lists (§2 Rule 4, §11).
- Uses shared glaucotrust.preprocessing.geometry (letterbox 512, bilinear RGB, nearest mask).
- Loss: 0.5 * soft_Dice + 0.5 * BCE (eps=1e-6).
- AdamW lr=3e-4, weight_decay=1e-4, batch_size=8, max_epochs=100, patience=15, seed=42.
- Verifies mask polarity strictly before training starts.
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
from glaucotrust.preprocessing.augment import D21_RECIPE_PARAMS, apply_d21_augmentation
from glaucotrust.preprocessing.geometry import (
    LOCALIZER_SIZE,
    binary_dice_and_iou,
    imagenet_normalize,
    letterbox_image,
    letterbox_mask,
)


def _load_mask_as_binary(path: Path, *, expected_fg: int | None = None) -> np.ndarray:
    """Load Chákṣu STAPLE RGBA/L mask, verifying polarity (bg=0, fg=255) & anti-aliased edge handling."""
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
        raise ValueError(f"Unexpected mask range [{lo}, {hi}] in {path} (expected [0, 255])")

    if expected_fg == 255 or expected_fg is None:
        mask = (arr2 > 127).astype(np.uint8)
    elif expected_fg == 0:
        mask = (arr2 <= 127).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported expected_fg={expected_fg} (expected 255 or 0)")

    fg_frac = float(mask.mean())
    if not (0.002 <= fg_frac <= 0.15):
        raise ValueError(f"Suspicious disc foreground fraction {fg_frac:.5f} in {path} (polarity check failed)")
    return mask


def _assert_no_papila(items: list[dict[str, str]]) -> None:
    for it in items:
        for k in ("image_path", "disc_mask_path", "image_id"):
            val = str(it.get(k, "")).lower()
            if "papila" in val or "ret0" in val or "ret1" in val or "ret2" in val:
                raise RuntimeError(f"STOP: Forbidden PAPILA-like path in localiser training list: {it}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train disc localiser on Chákṣu v2 STAPLE masks.")
    parser.add_argument("--data-root", type=Path, required=True, help="Extracted Chákṣu root (images/, staple/).")
    parser.add_argument("--split-json", type=Path, required=True, help="Output from build_chaksu_manifest.py.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-fg", type=int, required=True, help="Verified foreground pixel value (e.g. 255 or 0).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-hours", type=float, default=10.0)
    parser.add_argument(
        "--augment-recipe",
        choices=("flip_only", "d21_g1_retry"),
        default="flip_only",
        help="Training augmentation recipe (default flip_only matches WP3 v1; d21_g1_retry per D21).",
    )
    parser.add_argument("--checkpoint-filename", type=str, default="localizer.safetensors")
    parser.add_argument("--metrics-filename", type=str, default="localizer_train_metrics.json")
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

    train_items = [
        {"image_id": iid, **meta[iid]}
        for iid, role in sorted(roles.items())
        if role == "ext_seg_train"
    ]
    val_items = [
        {"image_id": iid, **meta[iid]}
        for iid, role in sorted(roles.items())
        if role == "ext_seg_val"
    ]
    _assert_no_papila(train_items)
    _assert_no_papila(val_items)

    # Pre-cache 512x512 letterboxed RGB/masks in /tmp to avoid repeatedly decoding large PNG/JPGs
    cache_dir = Path("/tmp/chaksu_lb512_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    for item in train_items + val_items:
        iid = item["image_id"]
        ic = cache_dir / f"{iid}_img.png"
        mc = cache_dir / f"{iid}_disc.png"
        if not ic.exists():
            with Image.open(args.data_root / item["image_path"]) as im:
                lb_im, _ = letterbox_image(im, size=LOCALIZER_SIZE)
                lb_im.save(ic, format="PNG")
        if not mc.exists():
            bin_m = _load_mask_as_binary(args.data_root / item["disc_mask_path"], expected_fg=args.expected_fg)
            lb_m = letterbox_mask(bin_m, size=LOCALIZER_SIZE)
            Image.fromarray(lb_m * 255, mode="L").save(mc, format="PNG")

    class CachedDiscDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]], augment_recipe: str | None) -> None:
            self.items = items
            self.augment_recipe = augment_recipe

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[Any, Any, str, str]:
            it = self.items[idx]
            iid = it["image_id"]
            cam = it["camera"]
            with Image.open(cache_dir / f"{iid}_img.png") as im:
                rgb = im.convert("RGB")
            with Image.open(cache_dir / f"{iid}_disc.png") as mm:
                mask_bin = (np.asarray(mm, dtype=np.uint8) > 0).astype(np.uint8)

            if self.augment_recipe == "flip_only":
                if random.random() < 0.5:
                    rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    mask_bin = np.fliplr(mask_bin).copy()
            elif self.augment_recipe == "d21_g1_retry":
                rgb, mask_bin = apply_d21_augmentation(rgb, mask_bin)
            elif self.augment_recipe is not None:
                raise ValueError(f"Unknown augment_recipe: {self.augment_recipe!r}")

            x = imagenet_normalize(rgb)
            mask = mask_bin.astype(np.float32)
            return torch.from_numpy(x), torch.from_numpy(mask).unsqueeze(0), iid, cam

    def _seed_worker(worker_id: int) -> None:
        wseed = (torch.initial_seed() + worker_id) % (2**32)
        random.seed(wseed)
        np.random.seed(wseed)

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        CachedDiscDataset(train_items, augment_recipe=args.augment_recipe),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        CachedDiscDataset(val_items, augment_recipe=None),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet_effb0(classes=1, encoder_weights="imagenet").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    cfg = {
        "task": "wp3_disc_localizer",
        "dataset": "chaksu-v2",
        "mask_source": "STAPLE",
        "expected_fg_value": args.expected_fg,
        "split_hash": split_data["summary"]["split_hash"],
        "train_n": len(train_items),
        "val_n": len(val_items),
        "input_size": LOCALIZER_SIZE,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "seed": args.seed,
        "loss": f"0.5*soft_dice(eps={DICE_EPS})+0.5*bce",
        "encoder": "efficientnet-b0 (imagenet)",
        "architecture": "smp.Unet",
        "augment_recipe": args.augment_recipe,
        "augment_params": D21_RECIPE_PARAMS if args.augment_recipe == "d21_g1_retry" else {"hflip_prob": 0.5},
        "papila_paths_in_train_or_val": 0,
    }
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest().upper()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / args.checkpoint_filename

    best_dice = -1.0
    best_epoch = 0
    best_cam_dice: dict[str, float] = {}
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
        all_dice: list[float] = []
        cam_dice: dict[str, list[float]] = defaultdict(list)
        with torch.no_grad():
            for x, y, _, cams in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                logits = model(x)
                loss = soft_dice_bce_loss(logits, y)
                bs = x.size(0)
                va_loss_sum += float(loss.item()) * bs
                va_n += bs
                preds = (torch.sigmoid(logits) >= MASK_THRESHOLD).cpu().numpy()[:, 0]
                targs = y.cpu().numpy()[:, 0]
                for p, t, cam in zip(preds, targs, cams, strict=True):
                    d, _ = binary_dice_and_iou(p, t)
                    all_dice.append(d)
                    cam_dice[str(cam)].append(d)
        va_loss = va_loss_sum / max(va_n, 1)
        mean_dice = float(np.mean(all_dice))
        per_cam = {c: round(float(np.mean(v)), 5) for c, v in sorted(cam_dice.items())}
        ep_sec = time.monotonic() - t_ep

        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "val_dice_mean": round(mean_dice, 5),
            "val_dice_by_camera": per_cam,
            "epoch_seconds": round(ep_sec, 2),
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)

        if mean_dice > best_dice:
            best_dice = mean_dice
            best_epoch = epoch
            best_cam_dice = per_cam
            epochs_no_improve = 0
            save_safetensors(model, ckpt_path)
        else:
            epochs_no_improve += 1

        elapsed_h = (time.monotonic() - t_start) / 3600.0
        if epoch == 1 and (elapsed_h * args.max_epochs) > args.max_train_hours:
            print(f"STOP: Projected {elapsed_h * args.max_epochs:.2f}h exceeds {args.max_train_hours}h cap.", flush=True)
            raise SystemExit(3)
        if elapsed_h >= args.max_train_hours:
            print(f"STOP: Elapsed {elapsed_h:.3f}h reached {args.max_train_hours}h hard cap at epoch {epoch}.", flush=True)
            break
        if epochs_no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (best={best_epoch}, dice={best_dice:.5f})", flush=True)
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
        "best_val_dice_mean": round(best_dice, 5),
        "best_val_dice_by_camera": best_cam_dice,
        "total_train_seconds": round(total_sec, 2),
        "total_train_hours": round(total_sec / 3600.0, 4),
        "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest().upper(),
        "history": history,
    }
    (args.output_dir / args.metrics_filename).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
