"""Chákṣu v2 leave-one-camera-out extension trainer & evaluator (docs/EXTENSION.md §5).

Supports:
  --target-camera Bosch   -> trains strictly on Remidio+Forus (1,200), adapts/evaluates on Bosch (145)
  --target-camera Forus   -> trains strictly on Remidio+Bosch (1,219), adapts/evaluates on Forus (126)

Same architecture (smp.Unet efficientnet-b0 imagenet), loss (0.5*soft_dice+0.5*bce),
K in {0, 5, 10, 20, 50}, arms (no_adaptation, offset, linear, cup_threshold,
number_only_decoder, mask_finetune 20 draws), and success rule (MAE <= 0.10 in >= 97.5% of draws),
using STAPLE vCDR. Explicitly discloses that K counts images where patient IDs are missing
(known Bosch P<n> pairs remain grouped!). Reports zero-shot bias at K=0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from glaucotrust.anatomy.vcdr import compute_sample_vcdr
from glaucotrust.models.segmentation import (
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
    largest_connected_component,
)

# Inlined from run_extension_gpu.py so this script executes cleanly via
# `python scripts/run_chaksu_holdout.py` without requiring repo root on sys.path.
TAUS: tuple[float, ...] = tuple(round(0.05 + 0.01 * i, 2) for i in range(95))  # 0.05 .. 0.99


def soft_vertical_span(prob_2d: Any, *, temp: float = 0.05, eps: float = 1e-6) -> Any:
    """Differentiable approximation to vertical extent (height) of a [B, H, W] probability map."""
    import torch

    w = torch.softmax(prob_2d / temp, dim=-1)
    row_occ = (w * prob_2d).sum(dim=-1)
    return row_occ.sum(dim=-1).clamp_min(eps)


def differentiable_soft_vcdr(disc_prob: Any, cup_prob: Any, *, temp: float = 0.05, eps: float = 1e-6) -> Any:
    """Compute differentiable soft vCDR for [B, H, W] continuous sigmoid maps."""
    cup_in_disc = cup_prob * disc_prob.detach()
    d_h = soft_vertical_span(disc_prob, temp=temp, eps=eps)
    c_h = soft_vertical_span(cup_in_disc, temp=temp, eps=eps)
    return (c_h / d_h).clamp(0.0, 1.5)


BOSCH_PAT_RE = re.compile(r"(P\d+)_Image[12]", re.IGNORECASE)


def _group_key(camera: str, image_id: str) -> str:
    if camera.lower() == "bosch":
        m = BOSCH_PAT_RE.search(image_id)
        if m:
            return f"bosch_{m.group(1).upper()}"
    return f"img_{image_id}"


def _load_chaksu_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im)
    arr2 = arr[:, :, 0] if arr.ndim == 3 else arr
    return (arr2 > 127).astype(np.uint8)


def _summarize_k(draws_out: list[dict[str, float]], *, has_dice: bool = True) -> dict[str, Any]:
    maes = np.array([d["mae"] for d in draws_out], dtype=np.float64)
    pct = float(np.mean(maes <= 0.10) * 100.0)
    res: dict[str, Any] = {
        "n_draws": len(draws_out),
        "vcdr_mae": {
            "mean": round(float(maes.mean()), 5),
            "median": round(float(np.median(maes)), 5),
            "p95": round(float(np.percentile(maes, 95)), 5),
            "p97_5": round(float(np.percentile(maes, 97.5)), 5),
            "pct_draws_le_0_10": round(pct, 2),
            "success_ge_97_5pct": pct >= 97.5,
        },
        "glaucoma_vs_healthy_auc": "N/A (no diagnosis labels in Chaksu STAPLE bundle)",
    }
    if has_dice:
        cd = np.array([d["cup_dice"] for d in draws_out], dtype=np.float64)
        dd = np.array([d["disc_dice"] for d in draws_out], dtype=np.float64)
        vr = np.array([d["valid_rate"] for d in draws_out], dtype=np.float64)
        res["cup_dice"] = {"mean": round(float(cd.mean()), 5), "median": round(float(np.median(cd)), 5)}
        res["disc_dice_mean"] = round(float(dd.mean()), 5)
        res["valid_rate_mean"] = round(float(vr.mean()), 5)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chaksu leave-one-camera-out extension trainer & evaluator.")
    parser.add_argument("--chaksu-dir", type=Path, required=True)
    parser.add_argument("--target-camera", type=str, choices=["Bosch", "Forus"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-draws", type=int, default=500)
    parser.add_argument("--decoder-draws", type=int, default=100)
    parser.add_argument("--mask-draws", type=int, default=20)
    parser.add_argument("--adapt-steps", type=int, default=40)
    parser.add_argument("--adapt-lr", type=float, default=1e-4)
    parser.add_argument("--max-gpu-hours", type=float, default=3.5)
    args = parser.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader, Dataset

    t_global = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = json.loads((args.chaksu_dir / "chaksu_rows.json").read_text(encoding="utf-8"))
    source_rows = [r for r in raw_rows if r["camera"] != args.target_camera]
    target_rows = [r for r in raw_rows if r["camera"] == args.target_camera]
    # Hard leak guard: zero target-camera rows in source
    assert all(r["camera"] != args.target_camera for r in source_rows)
    assert all(r["camera"] == args.target_camera for r in target_rows)

    # Stratified 85/15 source train/val split (seed 42, Bosch P<n> grouped)
    rng_sp = random.Random(args.seed)
    tr_rows, va_rows = [], []
    by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in source_rows:
        by_cam[r["camera"]].append(r)
    for cam in sorted(by_cam.keys()):
        grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in by_cam[cam]:
            grp[_group_key(cam, r["image_id"])].append(r)
        gkeys = sorted(grp.keys())
        rng_sp.shuffle(gkeys)
        n_val_target = max(1, int(round(0.15 * len(by_cam[cam]))))
        val_acc = 0
        for gk in gkeys:
            if val_acc < n_val_target:
                va_rows.extend(grp[gk])
                val_acc += len(grp[gk])
            else:
                tr_rows.extend(grp[gk])

    assert {r["image_id"] for r in tr_rows}.isdisjoint({r["image_id"] for r in va_rows})
    assert {r["image_id"] for r in tr_rows + va_rows}.isdisjoint({r["image_id"] for r in target_rows})

    # Pre-cache 4.5x ROI crops in /tmp
    roi_dir = Path(f"/tmp/chaksu_holdout_{args.target_camera.lower()}_roi")
    roi_dir.mkdir(parents=True, exist_ok=True)
    for r in tr_rows + va_rows:
        iid = r["image_id"]
        ic = roi_dir / f"{iid}_img.png"
        if ic.exists():
            continue
        db = _load_chaksu_mask(args.chaksu_dir / r["disc_mask_path"])
        cb = _load_chaksu_mask(args.chaksu_dir / r["cup_mask_path"])
        _, _, rbox, _ = compute_disc_bbox_and_crop(db, crop_scale=4.5, min_disc_area_fraction=0.001)
        assert rbox is not None
        with Image.open(args.chaksu_dir / r["image_path"]) as im:
            cim, _ = extract_square_crop(im, rbox, out_size=768)
            cim.save(ic, format="PNG")
        Image.fromarray(extract_square_mask_crop(db, rbox, out_size=768) * 255, mode="L").save(roi_dir / f"{iid}_disc.png")
        Image.fromarray(extract_square_mask_crop(cb, rbox, out_size=768) * 255, mode="L").save(roi_dir / f"{iid}_cup.png")

    class HoldoutDS(Dataset):
        def __init__(self, items: list[dict[str, Any]], is_train: bool) -> None:
            self.items = items
            self.is_train = is_train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[Any, Any]:
            iid = self.items[idx]["image_id"]
            with Image.open(roi_dir / f"{iid}_img.png") as im:
                roi_im = im.convert("RGB")
            with Image.open(roi_dir / f"{iid}_disc.png") as dm:
                disc = (np.asarray(dm, dtype=np.uint8) > 0).astype(np.uint8)
            with Image.open(roi_dir / f"{iid}_cup.png") as cm:
                cup = (np.asarray(cm, dtype=np.uint8) > 0).astype(np.uint8)
            rs = roi_im.size[0]
            diam = rs / 4.5
            if self.is_train:
                sc = random.uniform(2.5, 3.5)
                sx = random.uniform(-0.10, 0.10) * diam
                sy = random.uniform(-0.10, 0.10) * diam
                hf = random.random() < 0.5
                ang = random.uniform(-15.0, 15.0)
            else:
                sc, sx, sy, hf, ang = 3.0, 0.0, 0.0, False, 0.0
            side = max(1, int(round(diam * sc)))
            cx0 = int(round(rs / 2.0 + sx - side / 2.0))
            cy0 = int(round(rs / 2.0 + sy - side / 2.0))
            cbox = (cx0, cy0, cx0 + side, cy0 + side)
            cim, _ = extract_square_crop(roi_im, cbox, out_size=SEGMENTER_SIZE)
            dc = extract_square_mask_crop(disc, cbox, out_size=SEGMENTER_SIZE)
            cc = extract_square_mask_crop(cup, cbox, out_size=SEGMENTER_SIZE)
            if self.is_train:
                if hf:
                    cim = cim.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    dc = np.fliplr(dc).copy()
                    cc = np.fliplr(cc).copy()
                cim = cim.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
                dc = (
                    np.asarray(
                        Image.fromarray(dc * 255, mode="L").rotate(
                            ang, resample=Image.Resampling.NEAREST, fillcolor=0
                        ),
                        dtype=np.uint8,
                    )
                    > 0
                ).astype(np.uint8)
                cc = (
                    np.asarray(
                        Image.fromarray(cc * 255, mode="L").rotate(
                            ang, resample=Image.Resampling.NEAREST, fillcolor=0
                        ),
                        dtype=np.uint8,
                    )
                    > 0
                ).astype(np.uint8)
                cim = apply_photometric_transform(
                    cim,
                    brightness_factor=random.uniform(0.7, 1.3),
                    contrast_factor=random.uniform(0.7, 1.3),
                    gamma=random.uniform(0.7, 1.5),
                    hue_shift_frac=random.uniform(-0.04, 0.04),
                    saturation_factor=random.uniform(0.8, 1.2),
                    blur_sigma=random.uniform(0.2, 1.2) if random.random() < 0.5 else None,
                )
            return torch.from_numpy(imagenet_normalize(cim)), torch.from_numpy(np.stack([dc, cc], axis=0).astype(np.float32))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    g = torch.Generator()
    g.manual_seed(args.seed)
    tr_loader = DataLoader(HoldoutDS(tr_rows, True), batch_size=args.batch_size, shuffle=True, num_workers=2, generator=g)
    va_loader = DataLoader(HoldoutDS(va_rows, False), batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_unet_effb0(classes=2, encoder_weights="imagenet").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ckpt_path = args.output_dir / f"segmenter_holdout_{args.target_camera.lower()}.safetensors"
    best_score, best_ep, bad = -1.0, 0, 0
    best_val_d = best_val_c = 0.0

    for ep in range(1, args.max_epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            soft_dice_bce_loss(model(x), y).backward()
            opt.step()
        model.eval()
        ds_l, cs_l = [], []
        with torch.no_grad():
            for x, y in va_loader:
                pr = (torch.sigmoid(model(x.to(device))) >= MASK_THRESHOLD).cpu().numpy()
                tg = y.numpy()
                for pp, tt in zip(pr, tg, strict=True):
                    ds_l.append(binary_dice_and_iou(pp[0], tt[0])[0])
                    cs_l.append(binary_dice_and_iou(pp[1], tt[1])[0])
        dm, cm = float(np.mean(ds_l)), float(np.mean(cs_l))
        sc = 0.5 * (dm + cm)
        if sc > best_score:
            best_score, best_ep, bad = sc, ep, 0
            best_val_d, best_val_c = dm, cm
            save_safetensors(model, ckpt_path)
        else:
            bad += 1
        if ep % 10 == 0 or bad == 0:
            print(f"[{args.target_camera}] ep={ep} val_disc={dm:.5f} val_cup={cm:.5f} best={best_score:.5f}@{best_ep}", flush=True)
        if bad >= args.patience:
            break

    # Load best checkpoint & evaluate zero-shot + all extension arms on target camera
    load_state = ckpt_path
    from glaucotrust.models.segmentation import load_safetensors
    load_safetensors(model, load_state, device=device)
    model.to(device).eval()

    # Prepare target crops (GT 3.0x crops, identical evaluation frame)
    t_ids, t_groups, t_x, t_gd, t_gc, t_gv, t_dp, t_cp = [], [], [], [], [], [], [], []
    for r in sorted(target_rows, key=lambda x: x["image_id"]):
        db = _load_chaksu_mask(args.chaksu_dir / r["disc_mask_path"])
        cb = _load_chaksu_mask(args.chaksu_dir / r["cup_mask_path"])
        ok, _, cbox, _ = compute_disc_bbox_and_crop(db, crop_scale=3.0, min_disc_area_fraction=0.001)
        if not ok or cbox is None:
            continue
        with Image.open(args.chaksu_dir / r["image_path"]) as im:
            cim, _ = extract_square_crop(im, cbox, out_size=SEGMENTER_SIZE)
        dc = extract_square_mask_crop(db, cbox, out_size=SEGMENTER_SIZE)
        cc = extract_square_mask_crop(cb, cbox, out_size=SEGMENTER_SIZE)
        gv = compute_sample_vcdr(dc, cc, crop_box_xyxy=None, outside_max_frac=1.0)["vcdr"]
        if gv is None:
            continue
        xn = imagenet_normalize(cim)
        with torch.no_grad():
            pr = torch.sigmoid(model(torch.from_numpy(xn).unsqueeze(0).to(device)))[0].cpu().numpy().astype(np.float32)
        t_ids.append(r["image_id"])
        t_groups.append(_group_key(args.target_camera, r["image_id"]))
        t_x.append(xn)
        t_gd.append(dc)
        t_gc.append(cc)
        t_gv.append(float(gv))
        t_dp.append(pr[0])
        t_cp.append(pr[1])

    t_x_arr = np.stack(t_x)
    t_gd_arr = np.stack(t_gd)
    t_gc_arr = np.stack(t_gc)
    t_gv_arr = np.array(t_gv, dtype=np.float64)
    t_dp_arr = np.stack(t_dp)
    t_cp_arr = np.stack(t_cp)

    grp_to_idx: dict[str, list[int]] = defaultdict(list)
    for i, gk in enumerate(t_groups):
        grp_to_idx[gk].append(i)
    all_groups = sorted(grp_to_idx.keys())

    # Zero-shot K=0 stats + BIAS
    def _eval_probs(dp: np.ndarray, cp: np.ndarray, idxs: list[int], thr: float = 0.5) -> dict[str, float]:
        errs, biases, dds, cds = [], [], [], []
        n_v = 0
        for ii in idxs:
            dm = (dp[ii] >= MASK_THRESHOLD).astype(np.uint8)
            cm = (cp[ii] >= thr).astype(np.uint8)
            v = compute_sample_vcdr(dm, cm, crop_box_xyxy=(0, 0, SEGMENTER_SIZE, SEGMENTER_SIZE), outside_max_frac=0.05)
            dds.append(binary_dice_and_iou(np.zeros_like(dm) if v["disc_empty"] else largest_connected_component(dm), t_gd_arr[ii])[0])
            cds.append(binary_dice_and_iou(np.zeros_like(cm) if v["cup_empty"] else largest_connected_component(cm), t_gc_arr[ii])[0])
            if v["valid"] and v["vcdr"] is not None:
                n_v += 1
                errs.append(abs(float(v["vcdr"]) - float(t_gv_arr[ii])))
                biases.append(float(v["vcdr"]) - float(t_gv_arr[ii]))
        return {
            "mae": float(np.mean(errs)) if errs else float("nan"),
            "bias": float(np.mean(biases)) if biases else float("nan"),
            "bias_median": float(np.median(biases)) if biases else float("nan"),
            "cup_dice": float(np.mean(cds)),
            "disc_dice": float(np.mean(dds)),
            "valid_rate": n_v / float(len(idxs)),
        }

    zs_all = _eval_probs(t_dp_arr, t_cp_arr, list(range(len(t_ids))))
    print(f"ZERO_SHOT_{args.target_camera.upper()}:", json.dumps({k: round(v, 5) for k, v in zs_all.items()}), flush=True)

    # Precompute zero-shot predicted vCDR + tau table for offset/linear/cup_threshold
    n_t_eyes = len(t_ids)
    zs_vcdr = np.full(n_t_eyes, np.nan, dtype=np.float64)
    tau_vcdr = np.full((n_t_eyes, len(TAUS)), np.nan, dtype=np.float64)
    tau_cd = np.zeros((n_t_eyes, len(TAUS)), dtype=np.float32)
    tau_dd = np.zeros(n_t_eyes, dtype=np.float32)
    for i in range(n_t_eyes):
        dm = largest_connected_component((t_dp_arr[i] >= MASK_THRESHOLD).astype(np.uint8))
        tau_dd[i] = binary_dice_and_iou(dm, t_gd_arr[i])[0]
        v0 = compute_sample_vcdr(dm, (t_cp_arr[i] >= MASK_THRESHOLD).astype(np.uint8), crop_box_xyxy=(0, 0, SEGMENTER_SIZE, SEGMENTER_SIZE), outside_max_frac=0.05)
        if v0["valid"] and v0["vcdr"] is not None:
            zs_vcdr[i] = float(v0["vcdr"])
        ys_d, xs_d = np.nonzero(dm > 0)
        d_ok = len(ys_d) > 0 and not (int(xs_d.min()) <= 0 or int(xs_d.max()) >= SEGMENTER_SIZE - 1 or int(ys_d.min()) <= 0 or int(ys_d.max()) >= SEGMENTER_SIZE - 1)
        d_h = int(ys_d.max()) - int(ys_d.min()) + 1 if d_ok else 0
        dm_b = dm > 0
        gc_b = t_gc_arr[i] > 0
        gs = int(gc_b.sum())
        for ti, tau in enumerate(TAUS):
            cm_raw = (t_cp_arr[i] >= tau).astype(np.uint8)
            if int(cm_raw.sum()) == 0:
                continue
            cm = largest_connected_component(cm_raw) > 0
            cs = int(cm.sum())
            tau_cd[i, ti] = 2.0 * int((cm & gc_b).sum()) / float(cs + gs) if (cs + gs) > 0 else 0.0
            if d_ok and cs > 0 and float((cm & ~dm_b).sum() / float(cs)) <= 0.05:
                cc = cm & dm_b
                if cc.any():
                    yc = np.nonzero(cc)[0]
                    tau_vcdr[i, ti] = (int(yc.max()) - int(yc.min()) + 1) / float(d_h)

    # Generate deterministic 500 draws over groups (K counts images where patient IDs absent)
    valid_groups = sorted(gk for gk in all_groups if all(np.isfinite(zs_vcdr[i]) for i in grp_to_idx[gk]))
    rng_d = np.random.default_rng(20261224)
    draws: dict[str, list[list[str]]] = {}
    for k in (5, 10, 20, 50):
        draws[str(k)] = [sorted(rng_d.choice(valid_groups, size=k, replace=False).tolist()) for _ in range(args.n_draws)]

    arms_out: dict[str, Any] = {
        "no_adaptation": {"0": {**{k: round(v, 5) for k, v in zs_all.items()}, "pct_draws_le_0_10": 100.0 if zs_all["mae"] <= 0.10 else 0.0}},
        "offset": {},
        "linear": {},
        "cup_threshold": {},
        "number_only_decoder": {},
        "mask_finetune_upper_bound": {},
    }

    for k in (5, 10, 20, 50):
        off_l, lin_l, tau_l = [], [], []
        for ag in draws[str(k)]:
            aset = set(ag)
            eg = [gk for gk in all_groups if gk not in aset]
            assert aset.isdisjoint(eg)
            ai = [i for gk in ag for i in grp_to_idx[gk]]
            ei = [i for gk in eg for i in grp_to_idx[gk] if np.isfinite(zs_vcdr[i])]
            # Offset
            b_off = float(np.mean(t_gv_arr[ai] - zs_vcdr[ai]))
            off_l.append({"mae": float(np.mean(np.abs(np.clip(zs_vcdr[ei] + b_off, 0.0, 1.0) - t_gv_arr[ei])))})
            # Linear
            if float(np.var(zs_vcdr[ai])) < 1e-8:
                lin_p = np.clip(zs_vcdr[ei] + b_off, 0.0, 1.0)
            else:
                a_l, b_l = np.polyfit(zs_vcdr[ai], t_gv_arr[ai], 1)
                lin_p = np.clip(float(a_l) * zs_vcdr[ei] + float(b_l), 0.0, 1.0)
            lin_l.append({"mae": float(np.mean(np.abs(lin_p - t_gv_arr[ei])))})
            # Cup threshold
            ei_all = [i for gk in eg for i in grp_to_idx[gk]]
            best_ti, best_mae = 45, float("inf")
            for ti in range(len(TAUS)):
                vv = tau_vcdr[ai, ti]
                ok = np.isfinite(vv)
                if ok.sum() < max(1, int(0.8 * len(ai))):
                    continue
                mm = float(np.mean(np.abs(vv[ok] - t_gv_arr[ai][ok])))
                if mm < best_mae:
                    best_mae, best_ti = mm, ti
            ev = tau_vcdr[ei_all, best_ti]
            ok_e = np.isfinite(ev)
            tau_l.append({
                "mae": float(np.mean(np.abs(ev[ok_e] - t_gv_arr[ei_all][ok_e]))) if ok_e.any() else float("nan"),
                "cup_dice": float(tau_cd[ei_all, best_ti].mean()),
                "disc_dice": float(tau_dd[ei_all].mean()),
                "valid_rate": float(ok_e.mean()),
            })
        arms_out["offset"][str(k)] = _summarize_k(off_l, has_dice=False)
        arms_out["linear"][str(k)] = _summarize_k(lin_l, has_dice=False)
        arms_out["cup_threshold"][str(k)] = _summarize_k(tau_l, has_dice=True)

    # Preload 128 source crops for decoder-only retention loss
    rng_s = random.Random(42)
    src_pick_rows = rng_s.sample(tr_rows, min(128, len(tr_rows)))
    src_x_l, src_y_l = [], []
    for r in src_pick_rows:
        db = _load_chaksu_mask(args.chaksu_dir / r["disc_mask_path"])
        cb = _load_chaksu_mask(args.chaksu_dir / r["cup_mask_path"])
        ok, _, cbox, _ = compute_disc_bbox_and_crop(db, crop_scale=3.0, min_disc_area_fraction=0.001)
        if not ok or cbox is None:
            continue
        with Image.open(args.chaksu_dir / r["image_path"]) as im:
            cim, _ = extract_square_crop(im, cbox, out_size=SEGMENTER_SIZE)
        dc = extract_square_mask_crop(db, cbox, out_size=SEGMENTER_SIZE)
        cc = extract_square_mask_crop(cb, cbox, out_size=SEGMENTER_SIZE)
        src_x_l.append(imagenet_normalize(cim))
        src_y_l.append(np.stack([dc, cc], axis=0).astype(np.float32))
    src_x_arr = np.stack(src_x_l)
    src_y_arr = np.stack(src_y_l)

    base_dec = {k: v.detach().clone() for k, v in model.decoder.state_dict().items()}
    base_hd = {k: v.detach().clone() for k, v in model.segmentation_head.state_dict().items()}
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.encoder.eval()

    def _ft(ai: list[int], ei: list[int], use_masks: bool, dseed: int) -> dict[str, float]:
        torch.manual_seed(dseed)
        r_d = random.Random(dseed)
        model.decoder.load_state_dict(base_dec)
        model.segmentation_head.load_state_dict(base_hd)
        model.encoder.eval()
        model.decoder.train()
        model.segmentation_head.train()
        opt_d = torch.optim.AdamW(list(model.decoder.parameters()) + list(model.segmentation_head.parameters()), lr=args.adapt_lr, weight_decay=1e-4)
        bs_t = min(8, len(ai))
        for _ in range(args.adapt_steps):
            tp = r_d.sample(ai, bs_t) if len(ai) > bs_t else ai
            sp = r_d.sample(range(len(src_x_arr)), 4)
            xt = torch.from_numpy(t_x_arr[tp]).to(device)
            xs = torch.from_numpy(src_x_arr[sp]).to(device)
            ys = torch.from_numpy(src_y_arr[sp]).to(device)
            opt_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                ft = model.encoder(xt)
                fs = model.encoder(xs)
            lt = model.segmentation_head(model.decoder(ft))
            ls = model.segmentation_head(model.decoder(fs))
            l_src = soft_dice_bce_loss(ls, ys)
            if use_masks:
                ym = torch.from_numpy(np.stack([t_gd_arr[tp], t_gc_arr[tp]], axis=1).astype(np.float32)).to(device)
                l_tgt = soft_dice_bce_loss(lt, ym)
            else:
                pt = torch.sigmoid(lt)
                pv = differentiable_soft_vcdr(pt[:, 0], pt[:, 1], temp=0.05)
                tv = torch.from_numpy(t_gv_arr[tp].astype(np.float32)).to(device)
                l_tgt = torch.nn.functional.l1_loss(pv, tv)
            (l_tgt + l_src).backward()
            opt_d.step()
        model.eval()
        dp_e = np.empty((len(ei), SEGMENTER_SIZE, SEGMENTER_SIZE), dtype=np.float32)
        cp_e = np.empty((len(ei), SEGMENTER_SIZE, SEGMENTER_SIZE), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(ei), 16):
                ch = ei[st : st + 16]
                pe = torch.sigmoid(model(torch.from_numpy(t_x_arr[ch]).to(device))).cpu().numpy().astype(np.float32)
                dp_e[st : st + len(ch)] = pe[:, 0]
                cp_e[st : st + len(ch)] = pe[:, 1]
        # Map ei indices into 0..len(ei)-1 local arrays
        errs, dds, cds = [], [], []
        n_v = 0
        for loc_i, orig_i in enumerate(ei):
            dm = (dp_e[loc_i] >= MASK_THRESHOLD).astype(np.uint8)
            cm = (cp_e[loc_i] >= MASK_THRESHOLD).astype(np.uint8)
            v = compute_sample_vcdr(dm, cm, crop_box_xyxy=(0, 0, SEGMENTER_SIZE, SEGMENTER_SIZE), outside_max_frac=0.05)
            dds.append(binary_dice_and_iou(np.zeros_like(dm) if v["disc_empty"] else largest_connected_component(dm), t_gd_arr[orig_i])[0])
            cds.append(binary_dice_and_iou(np.zeros_like(cm) if v["cup_empty"] else largest_connected_component(cm), t_gc_arr[orig_i])[0])
            if v["valid"] and v["vcdr"] is not None:
                n_v += 1
                errs.append(abs(float(v["vcdr"]) - float(t_gv_arr[orig_i])))
        return {
            "mae": float(np.mean(errs)) if errs else float("nan"),
            "cup_dice": float(np.mean(cds)),
            "disc_dice": float(np.mean(dds)),
            "valid_rate": n_v / float(len(ei)),
        }

    for k in (5, 10, 20, 50):
        dl, ml = [], []
        for di, ag in enumerate(draws[str(k)][: args.decoder_draws]):
            if (time.monotonic() - t_global) / 3600.0 >= args.max_gpu_hours:
                break
            aset = set(ag)
            eg = [gk for gk in all_groups if gk not in aset]
            assert aset.isdisjoint(eg)
            ai = [i for gk in ag for i in grp_to_idx[gk]]
            ei = [i for gk in eg for i in grp_to_idx[gk]]
            dl.append(_ft(ai, ei, False, 1000 * k + di))
        if dl:
            arms_out["number_only_decoder"][str(k)] = _summarize_k(dl, has_dice=True)
        for di, ag in enumerate(draws[str(k)][: args.mask_draws]):
            if (time.monotonic() - t_global) / 3600.0 >= args.max_gpu_hours:
                break
            aset = set(ag)
            eg = [gk for gk in all_groups if gk not in aset]
            assert aset.isdisjoint(eg)
            ai = [i for gk in ag for i in grp_to_idx[gk]]
            ei = [i for gk in eg for i in grp_to_idx[gk]]
            ml.append(_ft(ai, ei, True, 5000 * k + di))
        if ml:
            arms_out["mask_finetune_upper_bound"][str(k)] = _summarize_k(ml, has_dice=True)

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "protocol": "docs/EXTENSION.md §5 (Chaksu leave-one-camera-out)",
        "target_camera": args.target_camera,
        "source_train_n": len(tr_rows),
        "source_val_n": len(va_rows),
        "target_n_evaluated": len(t_ids),
        "sampling_unit_note": "K counts images where patient IDs are missing (Forus & non-P* Bosch). Known Bosch P<n> pairs remain grouped.",
        "best_epoch": best_ep,
        "best_source_val_disc_dice": round(best_val_d, 5),
        "best_source_val_cup_dice": round(best_val_c, 5),
        "base_checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest().upper(),
        "zero_shot_target": {k: round(v, 5) for k, v in zs_all.items()},
        "elapsed_hours": round((time.monotonic() - t_global) / 3600.0, 4),
        "arms": arms_out,
    }
    out_j = args.output_dir / f"chaksu_holdout_{args.target_camera.lower()}_summary.json"
    out_j.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"CHAKSU_HOLDOUT_{args.target_camera.upper()}_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
