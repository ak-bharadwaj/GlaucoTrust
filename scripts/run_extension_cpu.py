"""Post-hoc extension CPU arms: K=0, offset, linear across 500 patient-grouped draws.

Strictly follows docs/EXTENSION.md (frozen at commit 88cf104):
- Post-hoc, PAPILA-informed, NO novel-algorithm claim.
- All original GlaucoTrust results and G3 = FAIL remain unchanged.
- Never scores a patient used to adapt (hard assertion inside every draw).
- Saves deterministic 500-draw patient splits so GPU arms reuse identical draws.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

K_VALUES: tuple[int, ...] = (0, 5, 10, 20, 50)
N_DRAWS = 500
MASTER_SEED = 20261224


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


def generate_patient_draws(eligible_patients: list[str], *, k_values: tuple[int, ...] = K_VALUES, n_draws: int = N_DRAWS, seed: int = MASTER_SEED) -> dict[str, list[list[str]]]:
    rng = np.random.default_rng(seed)
    pats = sorted(eligible_patients)
    draws: dict[str, list[list[str]]] = {}
    for k in k_values:
        if k == 0:
            draws["0"] = [[]]
            continue
        k_list: list[list[str]] = []
        for _ in range(n_draws):
            chosen = sorted(rng.choice(pats, size=k, replace=False).tolist())
            k_list.append(chosen)
        draws[str(k)] = k_list
    return draws


def _eval_draw(
    pred_vals: np.ndarray,
    gt1_vals: np.ndarray,
    gt2_vals: np.ndarray,
    labels_vals: np.ndarray,
) -> dict[str, float]:
    mae1 = float(np.mean(np.abs(pred_vals - gt1_vals)))
    mae2 = float(np.mean(np.abs(pred_vals - gt2_vals)))
    mae_avg = 0.5 * (mae1 + mae2)
    mask_gh = (labels_vals == 0) | (labels_vals == 1)
    auc = binary_auroc((labels_vals[mask_gh] == 1).astype(np.int64), pred_vals[mask_gh])
    return {"mae_exp1": mae1, "mae_exp2": mae2, "mae_avg": mae_avg, "auc_gh": auc if auc is not None else float("nan")}


def _summarize_draws(draw_metrics: list[dict[str, float]], *, cup_dice_avg_note: float | None = None) -> dict[str, Any]:
    m_avg = np.array([d["mae_avg"] for d in draw_metrics], dtype=np.float64)
    m1 = np.array([d["mae_exp1"] for d in draw_metrics], dtype=np.float64)
    m2 = np.array([d["mae_exp2"] for d in draw_metrics], dtype=np.float64)
    aucs = np.array([d["auc_gh"] for d in draw_metrics if np.isfinite(d["auc_gh"])], dtype=np.float64)
    pct_le_010 = float(np.mean(m_avg <= 0.10) * 100.0)
    pct_le_010_e1 = float(np.mean(m1 <= 0.10) * 100.0)
    pct_le_010_e2 = float(np.mean(m2 <= 0.10) * 100.0)
    return {
        "n_draws": len(draw_metrics),
        "vcdr_mae_avg": {
            "mean": round(float(m_avg.mean()), 5),
            "median": round(float(np.median(m_avg)), 5),
            "p95": round(float(np.percentile(m_avg, 95)), 5),
            "p97_5": round(float(np.percentile(m_avg, 97.5)), 5),
            "pct_draws_le_0_10": round(pct_le_010, 2),
            "success_ge_97_5pct": pct_le_010 >= 97.5,
        },
        "vcdr_mae_exp1": {
            "mean": round(float(m1.mean()), 5),
            "p97_5": round(float(np.percentile(m1, 97.5)), 5),
            "pct_draws_le_0_10": round(pct_le_010_e1, 2),
        },
        "vcdr_mae_exp2": {
            "mean": round(float(m2.mean()), 5),
            "p97_5": round(float(np.percentile(m2, 97.5)), 5),
            "pct_draws_le_0_10": round(pct_le_010_e2, 2),
        },
        "glaucoma_vs_healthy_auc": {
            "mean": round(float(aucs.mean()), 5),
            "median": round(float(np.median(aucs)), 5),
            "p02_5": round(float(np.percentile(aucs, 2.5)), 5),
            "p97_5": round(float(np.percentile(aucs, 97.5)), 5),
        },
        "cup_dice_avg": round(float(cup_dice_avg_note), 5) if cup_dice_avg_note is not None else None,
        "cup_dice_note": "unchanged zero-shot baseline (scalar-only calibration does not alter masks)",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run post-hoc extension CPU arms (K=0, offset, linear).")
    parser.add_argument("--s0-csv", type=Path, default=Path("reports/wp5/s0_eval_per_eye.csv"))
    parser.add_argument("--manifest-csv", type=Path, default=Path("data/manifests/papila_manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/extension"))
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Load patient_id and label_raw from PAPILA manifest
    meta_by_id: dict[str, tuple[str, int]] = {}
    with args.manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["dataset_id"] == "papila":
                meta_by_id[r["image_id"]] = (r["patient_id"], int(r["label_raw"]))

    rows = []
    cup_d1_all, cup_d2_all = [], []
    with args.s0_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            iid = r["image_id"]
            pid, lbl = meta_by_id[iid]
            cup_d1_all.append(float(r["cup_dice_exp1"]))
            cup_d2_all.append(float(r["cup_dice_exp2"]))
            if r["valid"] == "True" and r["pred_vcdr"] not in ("", "None"):
                rows.append(
                    {
                        "image_id": iid,
                        "patient_id": pid,
                        "label_raw": lbl,
                        "pred": float(r["pred_vcdr"]),
                        "gt1": float(r["gt_vcdr_exp1"]),
                        "gt2": float(r["gt_vcdr_exp2"]),
                        "gt_mean": 0.5 * (float(r["gt_vcdr_exp1"]) + float(r["gt_vcdr_exp2"])),
                    }
                )
    zero_shot_cup_dice_avg = 0.5 * (float(np.mean(cup_d1_all)) + float(np.mean(cup_d2_all)))

    by_pat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pat[r["patient_id"]].append(r)
    eligible_pats = sorted(by_pat.keys())

    # Require patients with BOTH eyes localized when sampling adaptation sets
    # (so 2 eyes per patient consistently; all valid held-out eyes still evaluated)
    complete_pats = sorted(p for p, rs in by_pat.items() if len(rs) == 2)
    draws = generate_patient_draws(complete_pats, k_values=K_VALUES, n_draws=N_DRAWS, seed=MASTER_SEED)
    draws_path = args.out_dir / "draws_seed20261224.json"
    draws_payload = {
        "master_seed": MASTER_SEED,
        "n_draws": N_DRAWS,
        "k_values": list(K_VALUES),
        "n_eligible_all_patients": len(eligible_pats),
        "n_complete_two_eye_patients": len(complete_pats),
        "draws": draws,
    }
    draws_path.write_text(json.dumps(draws_payload, indent=2) + "\n", encoding="utf-8")
    draws_hash = hashlib.sha256(draws_path.read_bytes()).hexdigest().upper()

    # Pack arrays for fast deterministic evaluation
    def _pack(pats: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sub = [r for p in pats for r in by_pat[p]]
        return (
            np.array([r["pred"] for r in sub], dtype=np.float64),
            np.array([r["gt1"] for r in sub], dtype=np.float64),
            np.array([r["gt2"] for r in sub], dtype=np.float64),
            np.array([r["gt_mean"] for r in sub], dtype=np.float64),
            np.array([r["label_raw"] for r in sub], dtype=np.int64),
        )

    all_p, all_g1, all_g2, _all_gm, all_lbl = _pack(eligible_pats)
    k0_eval = _eval_draw(all_p, all_g1, all_g2, all_lbl)

    results: dict[str, Any] = {
        "no_adaptation": {"0": _summarize_draws([k0_eval], cup_dice_avg_note=zero_shot_cup_dice_avg)},
        "offset": {},
        "linear": {},
    }

    for k in (5, 10, 20, 50):
        off_draws = []
        lin_draws = []
        for adapt_pats in draws[str(k)]:
            adapt_set = set(adapt_pats)
            eval_pats = [p for p in eligible_pats if p not in adapt_set]
            # HARD LEAKAGE ASSERTION
            assert adapt_set.isdisjoint(eval_pats), "LEAKAGE: patient in both adapt and eval!"

            tr_p, _tr_g1, _tr_g2, tr_gm, _tr_lbl = _pack(adapt_pats)
            ev_p, ev_g1, ev_g2, _ev_gm, ev_lbl = _pack(eval_pats)

            # Offset: b = mean(y_true - vcdr_pred)
            b_off = float(np.mean(tr_gm - tr_p))
            ev_off = np.clip(ev_p + b_off, 0.0, 1.0)
            off_draws.append(_eval_draw(ev_off, ev_g1, ev_g2, ev_lbl))

            # Linear: OLS y_true ~ a * vcdr_pred + b (fallback to offset if degenerate)
            if float(np.var(tr_p)) < 1e-8:
                ev_lin = ev_off
            else:
                a_lin, b_lin = np.polyfit(tr_p, tr_gm, 1)
                ev_lin = np.clip(float(a_lin) * ev_p + float(b_lin), 0.0, 1.0)
            lin_draws.append(_eval_draw(ev_lin, ev_g1, ev_g2, ev_lbl))

        results["offset"][str(k)] = _summarize_draws(off_draws, cup_dice_avg_note=zero_shot_cup_dice_avg)
        results["linear"][str(k)] = _summarize_draws(lin_draws, cup_dice_avg_note=zero_shot_cup_dice_avg)

    out_summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "protocol": "docs/EXTENSION.md (frozen at 88cf104)",
        "disclosure": "POST-HOC, PAPILA-INFORMED. NO NOVEL-ALGORITHM CLAIM. G3 = FAIL UNCHANGED.",
        "source_s0_csv_sha256": hashlib.sha256(args.s0_csv.read_bytes()).hexdigest().upper(),
        "draws_sha256": draws_hash,
        "master_seed": MASTER_SEED,
        "n_draws": N_DRAWS,
        "n_valid_eyes": len(rows),
        "n_unlocalized_eyes_excluded_from_vcdr": 488 - len(rows),
        "n_eligible_patients": len(eligible_pats),
        "n_complete_two_eye_patients_sampled": len(complete_pats),
        "zero_shot_cup_dice_avg_all_488": round(zero_shot_cup_dice_avg, 5),
        "arms": results,
    }
    out_path = args.out_dir / "cpu_arms_summary.json"
    out_path.write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
