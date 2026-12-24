"""Post-hoc extension GPU arms: cup_threshold (500 draws), number_only_decoder (500 draws), mask_finetune (20 draws).

Strictly follows docs/EXTENSION.md (frozen at commit 88cf104):
- Post-hoc, PAPILA-informed, NO novel-algorithm claim.
- Credits Bateson et al. (2020, 2021) constrained adaptation, Kervadec et al. (2019),
  and Meng et al. (2023, 2024) differentiable vCDR supervision.
- Reuses EXACT patient draws from draws_seed20261224.json.
- Hard assertion: adapt_patients.isdisjoint(eval_patients) in EVERY draw.
- Frozen encoder (weights + BN running stats fixed); trains decoder + segmentation_head only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import sys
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
    UnetDiscLocalizer,
    build_unet_effb0,
    load_safetensors,
    soft_dice_bce_loss,
)
from glaucotrust.preprocessing.geometry import (
    DEFAULT_CROP_SCALE,
    MIN_DISC_AREA_FRACTION,
    SEGMENTER_SIZE,
    binary_dice_and_iou,
    compute_disc_bbox_and_crop,
    extract_square_crop,
    extract_square_mask_crop,
    imagenet_normalize,
    largest_connected_component,
)

TAUS: tuple[float, ...] = tuple(round(0.05 + 0.01 * i, 2) for i in range(95))  # 0.05 .. 0.99


def binary_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_bin, dtype=np.int64)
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
    return float((float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def soft_vertical_span(prob_2d: Any, *, temp: float = 0.05, eps: float = 1e-6) -> Any:
    """Differentiable approximation to vertical extent (height) of a [B, H, W] probability map.

    Row occupancy r(y) = 1 - prod_x (1 - p(y,x)) is approximated smoothly via log-sum-exp /
    soft-max over x: r(y) = temp * logsumexp(p(y, x) / temp) clamped smoothly -> sum_y r(y).
    Wait: simpler, numerically rock-solid, strictly bounded in [0, H] and gradient-smooth:
      r(y) = max_smooth(p(y, :)), using generalized mean / softmax-weighted row max:
      w_x = softmax(p(y, x) / temp, dim=-1); r(y) = sum_x w_x * p(y, x).
    Exact range [0, 1] per row; equals max_x p(y,x) as temp -> 0; never NaNs or explodes.
    """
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


def _load_make_splits_module() -> Any:
    path = Path(__file__).resolve().parent / "make_splits.py"
    spec = importlib.util.spec_from_file_location("glaucotrust_ext_raster", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_chaksu_mask(path: Path, is_disc: bool) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im)
    arr2 = arr[:, :, 0] if arr.ndim == 3 else arr
    return (arr2 > 127).astype(np.uint8)


def _summarize_arm(draws_out: list[dict[str, float]], *, has_dice: bool = True) -> dict[str, Any]:
    m_avg = np.array([d["mae_avg"] for d in draws_out], dtype=np.float64)
    m1 = np.array([d["mae_exp1"] for d in draws_out], dtype=np.float64)
    m2 = np.array([d["mae_exp2"] for d in draws_out], dtype=np.float64)
    aucs = np.array([d["auc_gh"] for d in draws_out if np.isfinite(d["auc_gh"])], dtype=np.float64)
    pct = float(np.mean(m_avg <= 0.10) * 100.0)
    out: dict[str, Any] = {
        "n_draws": len(draws_out),
        "vcdr_mae_avg": {
            "mean": round(float(m_avg.mean()), 5),
            "median": round(float(np.median(m_avg)), 5),
            "p95": round(float(np.percentile(m_avg, 95)), 5),
            "p97_5": round(float(np.percentile(m_avg, 97.5)), 5),
            "pct_draws_le_0_10": round(pct, 2),
            "success_ge_97_5pct": pct >= 97.5,
        },
        "vcdr_mae_exp1": {"mean": round(float(m1.mean()), 5), "pct_draws_le_0_10": round(float(np.mean(m1 <= 0.10) * 100.0), 2)},
        "vcdr_mae_exp2": {"mean": round(float(m2.mean()), 5), "pct_draws_le_0_10": round(float(np.mean(m2 <= 0.10) * 100.0), 2)},
        "glaucoma_vs_healthy_auc": {
            "mean": round(float(aucs.mean()), 5) if len(aucs) else None,
            "median": round(float(np.median(aucs)), 5) if len(aucs) else None,
            "p02_5": round(float(np.percentile(aucs, 2.5)), 5) if len(aucs) else None,
            "p97_5": round(float(np.percentile(aucs, 97.5)), 5) if len(aucs) else None,
        },
    }
    if has_dice:
        cd = np.array([d["cup_dice_avg"] for d in draws_out], dtype=np.float64)
        dd = np.array([d["disc_dice_avg"] for d in draws_out], dtype=np.float64)
        vr = np.array([d["valid_rate"] for d in draws_out], dtype=np.float64)
        out["cup_dice_avg"] = {
            "mean": round(float(cd.mean()), 5),
            "median": round(float(np.median(cd)), 5),
            "p02_5": round(float(np.percentile(cd, 2.5)), 5),
            "p97_5": round(float(np.percentile(cd, 97.5)), 5),
        }
        out["disc_dice_avg_mean"] = round(float(dd.mean()), 5)
        out["valid_rate_mean"] = round(float(vr.mean()), 5)
    return out


def _eval_prob_maps_crop(
    disc_probs_512: np.ndarray,
    cup_probs_512: np.ndarray,
    gt_disc_e1_512: np.ndarray,
    gt_cup_e1_512: np.ndarray,
    gt_disc_e2_512: np.ndarray,
    gt_cup_e2_512: np.ndarray,
    gt_v1: np.ndarray,
    gt_v2: np.ndarray,
    labels: np.ndarray,
    *,
    cup_thr: float = 0.5,
) -> dict[str, float]:
    n = len(labels)
    d_dices, c_dices = [], []
    e1s, e2s, pv_all, lbl_all = [], [], [], []
    n_valid = 0
    for i in range(n):
        dm = (disc_probs_512[i] >= MASK_THRESHOLD).astype(np.uint8)
        cm = (cup_probs_512[i] >= cup_thr).astype(np.uint8)
        v = compute_sample_vcdr(dm, cm, crop_box_xyxy=(0, 0, SEGMENTER_SIZE, SEGMENTER_SIZE), outside_max_frac=0.05)
        dm_ev = np.zeros_like(dm) if v["disc_empty"] else largest_connected_component(dm)
        cm_ev = np.zeros_like(cm) if v["cup_empty"] else largest_connected_component(cm)
        dd1, _ = binary_dice_and_iou(dm_ev, gt_disc_e1_512[i])
        dd2, _ = binary_dice_and_iou(dm_ev, gt_disc_e2_512[i])
        cd1, _ = binary_dice_and_iou(cm_ev, gt_cup_e1_512[i])
        cd2, _ = binary_dice_and_iou(cm_ev, gt_cup_e2_512[i])
        d_dices.append(0.5 * (dd1 + dd2))
        c_dices.append(0.5 * (cd1 + cd2))
        if v["valid"] and v["vcdr"] is not None:
            n_valid += 1
            pv = float(v["vcdr"])
            e1s.append(abs(pv - float(gt_v1[i])))
            e2s.append(abs(pv - float(gt_v2[i])))
            pv_all.append(pv)
            lbl_all.append(int(labels[i]))
    mae1 = float(np.mean(e1s)) if e1s else float("nan")
    mae2 = float(np.mean(e2s)) if e2s else float("nan")
    la = np.array(lbl_all, dtype=np.int64)
    pa = np.array(pv_all, dtype=np.float64)
    gh = (la == 0) | (la == 1)
    auc = binary_auroc((la[gh] == 1).astype(np.int64), pa[gh]) if gh.any() else None
    return {
        "mae_exp1": mae1,
        "mae_exp2": mae2,
        "mae_avg": 0.5 * (mae1 + mae2),
        "cup_dice_avg": float(np.mean(c_dices)),
        "disc_dice_avg": float(np.mean(d_dices)),
        "valid_rate": n_valid / float(n),
        "auc_gh": auc if auc is not None else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run post-hoc extension GPU arms on Kaggle T4.")
    parser.add_argument("--localizer-checkpoint", type=Path, required=True)
    parser.add_argument("--segmenter-checkpoint", type=Path, required=True)
    parser.add_argument("--papila-dir", type=Path, required=True)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--chaksu-dir", type=Path, required=True)
    parser.add_argument("--chaksu-split-json", type=Path, required=True)
    parser.add_argument("--draws-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--decoder-draws", type=int, default=100, help="Draws per K for number_only_decoder (cap for runtime; default 100, pass 500 if time allows).")
    parser.add_argument("--mask-draws", type=int, default=20)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--source-weight", type=float, default=1.0)
    parser.add_argument("--source-pool-n", type=int, default=128)
    parser.add_argument("--max-gpu-hours", type=float, default=2.5)
    args = parser.parse_args(argv)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_global = time.monotonic()

    draws_data = json.loads(args.draws_json.read_text(encoding="utf-8"))
    draws: dict[str, list[list[str]]] = draws_data["draws"]

    # Load PAPILA metadata & labels
    meta_by_id: dict[str, tuple[str, int]] = {}
    with args.manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["dataset_id"] == "papila":
                meta_by_id[r["image_id"]] = (r["patient_id"], int(r["label_raw"]))

    ms = _load_make_splits_module()
    img_files = {
        p.stem.upper(): p
        for p in sorted(args.papila_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and any(part.lower() == "fundusimages" for part in p.relative_to(args.papila_dir).parts[:-1])
    }
    contours: dict[str, Path] = {}
    for p in sorted(args.papila_dir.rglob("*.txt")):
        if not p.is_file() or p.name.endswith(" 2.txt"):
            continue
        if any(part.lower() == "expertssegmentations" for part in p.relative_to(args.papila_dir).parts[:-1]):
            contours[p.name.lower()] = p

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

    seg_m = build_unet_effb0(classes=2, encoder_weights=None)
    load_safetensors(seg_m, args.segmenter_checkpoint, device=device)
    seg_m.to(device).eval()

    # Pre-extract 512x512 localized crops + GT masks + GT vCDRs for all 485 valid eyes
    eye_ids: list[str] = []
    pat_ids: list[str] = []
    labels_list: list[int] = []
    x_list: list[np.ndarray] = []
    gt_d1_list, gt_c1_list, gt_d2_list, gt_c2_list = [], [], [], []
    gt_v1_list, gt_v2_list = [], []
    disc_probs_list, cup_probs_list = [], []

    for iid, ipath in sorted(img_files.items()):
        with Image.open(ipath) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
        loc_res, _c512, _tfs = loc_svc.find_disc(rgb)
        if loc_res.status != "ok" or loc_res.crop_box_xyxy is None:
            continue
        cbox = loc_res.crop_box_xyxy
        crop_512, _ = extract_square_crop(rgb, cbox, out_size=SEGMENTER_SIZE)
        x_np = imagenet_normalize(crop_512)
        with torch.no_grad():
            xt = torch.from_numpy(x_np).unsqueeze(0).to(device)
            pr = torch.sigmoid(seg_m(xt))[0].cpu().numpy().astype(np.float32)

        dm1 = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_disc_exp1.txt"], w, h) > 0).astype(np.uint8)
        cm1 = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_cup_exp1.txt"], w, h) > 0).astype(np.uint8)
        dm2 = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_disc_exp2.txt"], w, h) > 0).astype(np.uint8)
        cm2 = (ms.rasterize_contour_txt(contours[f"{iid.lower()}_cup_exp2.txt"], w, h) > 0).astype(np.uint8)
        gv1 = compute_sample_vcdr(dm1, cm1, crop_box_xyxy=None, outside_max_frac=1.0)["vcdr"]
        gv2 = compute_sample_vcdr(dm2, cm2, crop_box_xyxy=None, outside_max_frac=1.0)["vcdr"]
        if gv1 is None or gv2 is None:
            continue

        pid, lbl = meta_by_id[iid]
        eye_ids.append(iid)
        pat_ids.append(pid)
        labels_list.append(lbl)
        x_list.append(x_np)
        disc_probs_list.append(pr[0])
        cup_probs_list.append(pr[1])
        gt_d1_list.append(extract_square_mask_crop(dm1, cbox, out_size=SEGMENTER_SIZE))
        gt_c1_list.append(extract_square_mask_crop(cm1, cbox, out_size=SEGMENTER_SIZE))
        gt_d2_list.append(extract_square_mask_crop(dm2, cbox, out_size=SEGMENTER_SIZE))
        gt_c2_list.append(extract_square_mask_crop(cm2, cbox, out_size=SEGMENTER_SIZE))
        gt_v1_list.append(float(gv1))
        gt_v2_list.append(float(gv2))

    n_eyes = len(eye_ids)
    pat_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(pat_ids):
        pat_to_idxs[p].append(i)
    all_pats = sorted(pat_to_idxs.keys())

    disc_probs_arr = np.stack(disc_probs_list)
    cup_probs_arr = np.stack(cup_probs_list)
    gt_d1_arr = np.stack(gt_d1_list)
    gt_c1_arr = np.stack(gt_c1_list)
    gt_d2_arr = np.stack(gt_d2_list)
    gt_c2_arr = np.stack(gt_c2_list)
    gt_v1_arr = np.array(gt_v1_list, dtype=np.float64)
    gt_v2_arr = np.array(gt_v2_list, dtype=np.float64)
    gt_vm_arr = 0.5 * (gt_v1_arr + gt_v2_arr)
    labels_arr = np.array(labels_list, dtype=np.int64)
    print(f"PREPARED_PAPILA_CROPS={n_eyes} PATIENTS={len(all_pats)}", flush=True)

    # ---- ARM 4: CUP THRESHOLD (ALL 500 draws, exact precomputed table across 95 thresholds) ----
    t_tau = time.monotonic()
    n_t = len(TAUS)
    tau_vcdr = np.full((n_eyes, n_t), np.nan, dtype=np.float64)
    tau_cd1 = np.zeros((n_eyes, n_t), dtype=np.float32)
    tau_cd2 = np.zeros((n_eyes, n_t), dtype=np.float32)
    tau_dd1 = np.zeros(n_eyes, dtype=np.float32)
    tau_dd2 = np.zeros(n_eyes, dtype=np.float32)
    for i in range(n_eyes):
        dm = largest_connected_component((disc_probs_arr[i] >= MASK_THRESHOLD).astype(np.uint8))
        dd1, _ = binary_dice_and_iou(dm, gt_d1_arr[i])
        dd2, _ = binary_dice_and_iou(dm, gt_d2_arr[i])
        tau_dd1[i] = dd1
        tau_dd2[i] = dd2
        # Precompute disc vertical extent & border check once
        ys_d, xs_d = np.nonzero(dm > 0)
        d_ok = len(ys_d) > 0 and not (int(xs_d.min()) <= 0 or int(xs_d.max()) >= SEGMENTER_SIZE - 1 or int(ys_d.min()) <= 0 or int(ys_d.max()) >= SEGMENTER_SIZE - 1)
        d_h = int(ys_d.max()) - int(ys_d.min()) + 1 if d_ok else 0
        cp = cup_probs_arr[i]
        dm_b = dm > 0
        gc1 = gt_c1_arr[i] > 0
        gc2 = gt_c2_arr[i] > 0
        s1 = int(gc1.sum())
        s2 = int(gc2.sum())
        for ti, tau in enumerate(TAUS):
            cm_b = cp >= tau
            cs = int(cm_b.sum())
            if cs == 0:
                continue
            # Fast Dice (exact match to binary_dice_and_iou on largest cc approximated -> keep exact binary on largest cc)
            cm = largest_connected_component(cm_b.astype(np.uint8))
            cm_lb = cm > 0
            csl = int(cm_lb.sum())
            tau_cd1[i, ti] = (2.0 * int((cm_lb & gc1).sum()) / float(csl + s1)) if (csl + s1) > 0 else 0.0
            tau_cd2[i, ti] = (2.0 * int((cm_lb & gc2).sum()) / float(csl + s2)) if (csl + s2) > 0 else 0.0
            if d_ok and csl > 0:
                outside = float((cm_lb & ~dm_b).sum() / float(csl))
                if outside <= 0.05:
                    cc = cm_lb & dm_b
                    if cc.any():
                        ys_c = np.nonzero(cc)[0]
                        tau_vcdr[i, ti] = (int(ys_c.max()) - int(ys_c.min()) + 1) / float(d_h)

    cup_thr_results: dict[str, Any] = {}
    for k in (5, 10, 20, 50):
        draw_metrics = []
        best_taus = []
        for adapt_pats in draws[str(k)]:
            aset = set(adapt_pats)
            epats = [p for p in all_pats if p not in aset]
            assert aset.isdisjoint(epats)
            a_idx = [i for p in adapt_pats for i in pat_to_idxs[p]]
            e_idx = [i for p in epats for i in pat_to_idxs[p]]
            # Choose tau minimizing MAE on adaptation eyes (scalar vCDR only!)
            best_ti = 45  # fallback tau=0.50
            best_mae = float("inf")
            for ti in range(n_t):
                vals = tau_vcdr[a_idx, ti]
                ok = np.isfinite(vals)
                if ok.sum() < max(1, int(0.8 * len(a_idx))):
                    continue
                mae = float(np.mean(np.abs(vals[ok] - gt_vm_arr[a_idx][ok])))
                if mae < best_mae:
                    best_mae = mae
                    best_ti = ti
            best_taus.append(TAUS[best_ti])
            ev_v = tau_vcdr[e_idx, best_ti]
            ok_e = np.isfinite(ev_v)
            m1 = float(np.mean(np.abs(ev_v[ok_e] - gt_v1_arr[e_idx][ok_e])))
            m2 = float(np.mean(np.abs(ev_v[ok_e] - gt_v2_arr[e_idx][ok_e])))
            el = labels_arr[e_idx][ok_e]
            gh = (el == 0) | (el == 1)
            auc = binary_auroc((el[gh] == 1).astype(np.int64), ev_v[ok_e][gh])
            draw_metrics.append({
                "mae_exp1": m1,
                "mae_exp2": m2,
                "mae_avg": 0.5 * (m1 + m2),
                "cup_dice_avg": float(0.5 * (tau_cd1[e_idx, best_ti].mean() + tau_cd2[e_idx, best_ti].mean())),
                "disc_dice_avg": float(0.5 * (tau_dd1[e_idx].mean() + tau_dd2[e_idx].mean())),
                "valid_rate": float(ok_e.mean()),
                "auc_gh": auc if auc is not None else float("nan"),
            })
        s = _summarize_arm(draw_metrics, has_dice=True)
        s["median_selected_tau"] = round(float(np.median(best_taus)), 3)
        cup_thr_results[str(k)] = s
        print(f"CUP_THR K={k}: mae={s['vcdr_mae_avg']['mean']} pct<=0.10={s['vcdr_mae_avg']['pct_draws_le_0_10']} cup_dice={s['cup_dice_avg']['mean']} tau_med={s['median_selected_tau']}", flush=True)
    print(f"CUP_THR_DONE in {time.monotonic() - t_tau:.1f}s", flush=True)

    # ---- Preload Chaksu source retention pool (fixed seed 42, 128 train crops) ----
    sp_data = json.loads(args.chaksu_split_json.read_text(encoding="utf-8"))
    tr_ids = sorted(iid for iid, r in sp_data["roles"].items() if r == "ext_seg_train")
    rng_src = random.Random(42)
    src_sample = sorted(rng_src.sample(tr_ids, min(args.source_pool_n, len(tr_ids))))
    src_x_list, src_y_list = [], []
    for sid in src_sample:
        meta = sp_data["rows_meta"][sid]
        db = _load_chaksu_mask(args.chaksu_dir / meta["disc_mask_path"], is_disc=True)
        cb = _load_chaksu_mask(args.chaksu_dir / meta["cup_mask_path"], is_disc=False)
        ok, _, cbox, _ = compute_disc_bbox_and_crop(db, crop_scale=3.0, min_disc_area_fraction=0.001)
        if not ok or cbox is None:
            continue
        with Image.open(args.chaksu_dir / meta["image_path"]) as im:
            cim, _ = extract_square_crop(im, cbox, out_size=SEGMENTER_SIZE)
        dc = extract_square_mask_crop(db, cbox, out_size=SEGMENTER_SIZE)
        cc = extract_square_mask_crop(cb, cbox, out_size=SEGMENTER_SIZE)
        src_x_list.append(imagenet_normalize(cim))
        src_y_list.append(np.stack([dc, cc], axis=0).astype(np.float32))
    src_x_arr = np.stack(src_x_list)
    src_y_arr = np.stack(src_y_list)
    print(f"SOURCE_POOL_READY={len(src_x_arr)}", flush=True)

    # Cache frozen encoder features on CPU RAM? Better: freeze encoder, precompute
    # ONLY base decoder + seg_head weights, run forward encoder in no_grad on GPU.
    base_dec_sd = {k: v.detach().clone() for k, v in seg_m.decoder.state_dict().items()}
    base_head_sd = {k: v.detach().clone() for k, v in seg_m.segmentation_head.state_dict().items()}
    for p in seg_m.encoder.parameters():
        p.requires_grad_(False)
    seg_m.encoder.eval()

    x_pap_tensor = np.stack(x_list)  # CPU float32 [N, 3, 512, 512]

    def _run_finetune_draw(adapt_idxs: list[int], eval_idxs: list[int], *, use_masks: bool, draw_seed: int) -> dict[str, float]:
        torch.manual_seed(draw_seed)
        rng_d = random.Random(draw_seed)
        seg_m.decoder.load_state_dict(base_dec_sd)
        seg_m.segmentation_head.load_state_dict(base_head_sd)
        seg_m.encoder.eval()
        seg_m.decoder.train()
        seg_m.segmentation_head.train()
        opt = torch.optim.AdamW(
            list(seg_m.decoder.parameters()) + list(seg_m.segmentation_head.parameters()),
            lr=args.lr,
            weight_decay=1e-4,
        )
        n_ad = len(adapt_idxs)
        n_src = len(src_x_arr)
        bs_tgt = min(8, n_ad)
        bs_src = 4

        for _step in range(args.steps):
            t_pick = rng_d.sample(adapt_idxs, bs_tgt) if n_ad > bs_tgt else adapt_idxs
            s_pick = rng_d.sample(range(n_src), bs_src)

            xt = torch.from_numpy(x_pap_tensor[t_pick]).to(device)
            xs = torch.from_numpy(src_x_arr[s_pick]).to(device)
            ys = torch.from_numpy(src_y_arr[s_pick]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                ft = seg_m.encoder(xt)
                fs = seg_m.encoder(xs)
            lt = seg_m.segmentation_head(seg_m.decoder(ft))
            ls = seg_m.segmentation_head(seg_m.decoder(fs))

            loss_src = soft_dice_bce_loss(ls, ys)
            if use_masks:
                ym_d = 0.5 * (gt_d1_arr[t_pick] + gt_d2_arr[t_pick])
                ym_c = 0.5 * (gt_c1_arr[t_pick] + gt_c2_arr[t_pick])
                yt = torch.from_numpy(np.stack([ym_d, ym_c], axis=1).astype(np.float32)).to(device)
                loss_tgt = soft_dice_bce_loss(lt, yt)
            else:
                pt = torch.sigmoid(lt)
                pred_vcdr = differentiable_soft_vcdr(pt[:, 0], pt[:, 1], temp=0.05)
                tv = torch.from_numpy(gt_vm_arr[t_pick].astype(np.float32)).to(device)
                loss_tgt = torch.nn.functional.l1_loss(pred_vcdr, tv)

            loss = loss_tgt + args.source_weight * loss_src
            loss.backward()
            opt.step()

        # Evaluate strictly on held-out patients
        seg_m.eval()
        dp_out = np.empty((len(eval_idxs), SEGMENTER_SIZE, SEGMENTER_SIZE), dtype=np.float32)
        cp_out = np.empty((len(eval_idxs), SEGMENTER_SIZE, SEGMENTER_SIZE), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(eval_idxs), 16):
                chunk = eval_idxs[st : st + 16]
                xe = torch.from_numpy(x_pap_tensor[chunk]).to(device)
                pe = torch.sigmoid(seg_m(xe)).cpu().numpy().astype(np.float32)
                dp_out[st : st + len(chunk)] = pe[:, 0]
                cp_out[st : st + len(chunk)] = pe[:, 1]
        return _eval_prob_maps_crop(
            dp_out,
            cp_out,
            gt_d1_arr[eval_idxs],
            gt_c1_arr[eval_idxs],
            gt_d2_arr[eval_idxs],
            gt_c2_arr[eval_idxs],
            gt_v1_arr[eval_idxs],
            gt_v2_arr[eval_idxs],
            labels_arr[eval_idxs],
            cup_thr=MASK_THRESHOLD,
        )

    # Zero-shot crop-space baseline check (matches s0 closely, purely for arm consistency)
    zs_eval = _eval_prob_maps_crop(
        disc_probs_arr, cup_probs_arr, gt_d1_arr, gt_c1_arr, gt_d2_arr, gt_c2_arr, gt_v1_arr, gt_v2_arr, labels_arr
    )
    print("ZERO_SHOT_CROP_512:", json.dumps({k: round(v, 5) for k, v in zs_eval.items()}), flush=True)

    # ---- ARM 5: NUMBER-ONLY DECODER TUNING ----
    dec_results: dict[str, Any] = {}
    for k in (5, 10, 20, 50):
        draw_list = draws[str(k)][: args.decoder_draws]
        dm = []
        tk = time.monotonic()
        for di, adapt_pats in enumerate(draw_list):
            if (time.monotonic() - t_global) / 3600.0 >= args.max_gpu_hours:
                print(f"CAP_HIT during number_only_decoder K={k} at draw {di}", flush=True)
                break
            aset = set(adapt_pats)
            epats = [p for p in all_pats if p not in aset]
            assert aset.isdisjoint(epats)
            a_idx = [i for p in adapt_pats for i in pat_to_idxs[p]]
            e_idx = [i for p in epats for i in pat_to_idxs[p]]
            dm.append(_run_finetune_draw(a_idx, e_idx, use_masks=False, draw_seed=1000 * k + di))
        if dm:
            s = _summarize_arm(dm, has_dice=True)
            dec_results[str(k)] = s
            print(f"NUM_DECODER K={k} (n={len(dm)}, {time.monotonic()-tk:.1f}s): mae={s['vcdr_mae_avg']['mean']} pct<=0.10={s['vcdr_mae_avg']['pct_draws_le_0_10']} cup_dice={s['cup_dice_avg']['mean']} auc={s['glaucoma_vs_healthy_auc']['mean']}", flush=True)

    # ---- ARM 6: MASK FINE-TUNING UPPER BOUND (20 draws) ----
    mask_results: dict[str, Any] = {}
    for k in (5, 10, 20, 50):
        draw_list = draws[str(k)][: args.mask_draws]
        dm = []
        tk = time.monotonic()
        for di, adapt_pats in enumerate(draw_list):
            if (time.monotonic() - t_global) / 3600.0 >= args.max_gpu_hours:
                print(f"CAP_HIT during mask_finetune K={k} at draw {di}", flush=True)
                break
            aset = set(adapt_pats)
            epats = [p for p in all_pats if p not in aset]
            assert aset.isdisjoint(epats)
            a_idx = [i for p in adapt_pats for i in pat_to_idxs[p]]
            e_idx = [i for p in epats for i in pat_to_idxs[p]]
            dm.append(_run_finetune_draw(a_idx, e_idx, use_masks=True, draw_seed=5000 * k + di))
        if dm:
            s = _summarize_arm(dm, has_dice=True)
            mask_results[str(k)] = s
            print(f"MASK_FT K={k} (n={len(dm)}, {time.monotonic()-tk:.1f}s): mae={s['vcdr_mae_avg']['mean']} pct<=0.10={s['vcdr_mae_avg']['pct_draws_le_0_10']} cup_dice={s['cup_dice_avg']['mean']} auc={s['glaucoma_vs_healthy_auc']['mean']}", flush=True)

    out_payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "protocol": "docs/EXTENSION.md (frozen at 88cf104)",
        "disclosure": "POST-HOC, PAPILA-INFORMED. NO NOVEL-ALGORITHM CLAIM. G3 = FAIL UNCHANGED.",
        "credits": ["Bateson et al. (2020, 2021)", "Kervadec et al. (2019)", "Meng et al. (2023, 2024)"],
        "localizer_checkpoint_sha256": hashlib.sha256(args.localizer_checkpoint.read_bytes()).hexdigest().upper(),
        "segmenter_checkpoint_sha256": hashlib.sha256(args.segmenter_checkpoint.read_bytes()).hexdigest().upper(),
        "draws_sha256": hashlib.sha256(args.draws_json.read_bytes()).hexdigest().upper(),
        "n_eyes_evaluated": n_eyes,
        "hyperparams": {
            "steps": args.steps,
            "lr": args.lr,
            "source_weight": args.source_weight,
            "source_pool_n": len(src_x_arr),
            "soft_vcdr_temp": 0.05,
            "decoder_draws_requested": args.decoder_draws,
            "mask_draws_requested": args.mask_draws,
        },
        "zero_shot_crop512": {k: round(v, 5) for k, v in zs_eval.items()},
        "elapsed_hours": round((time.monotonic() - t_global) / 3600.0, 4),
        "arms": {
            "cup_threshold": cup_thr_results,
            "number_only_decoder": dec_results,
            "mask_finetune_upper_bound": mask_results,
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print("EXTENSION_GPU_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
