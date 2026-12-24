"""Approved D9 unified offline evaluation metrics & 2,000 patient-level bootstrap.

Authoritative references:
- docs/GlaucoTrust Master Plan.md §6 (Metrics, Statistics)
- docs/DECISIONS.md D9 (approved 2026-12-22), D13 (10 equal-width ECE bins)

Key D9 invariants:
- Quality-rejected OR localisation-failed eyes enter the explicit "rejected_no_pred"
  confusion-matrix column, are NEVER assigned a predicted class, and count as a
  false negative for their true class (staying in every recall / F1 denominator).
- Risk-coverage & AURC rank rejected/failed eyes at lowest confidence (0.0) and use
  TIE-AVERAGING ONLY across tied confidence scores (report tie count).
- Probabilistic metrics (ECE, Brier, OvR AUC) run on predicted eyes only, explicitly
  reporting n_excluded_no_probs alongside every value.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

CLASS_ORDER: tuple[str, str, str] = ("healthy", "glaucoma", "suspect")
N_CLASSES = 3


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None = None,
    *,
    n_bins_ece: int = 10,
) -> dict[str, Any]:
    """Compute all-eye D9 metrics. y_pred == -1 marks 'rejected_no_pred' (no predicted class)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n_total = len(yt)
    if n_total == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    # Confusion matrix: rows = true [0, 1, 2], cols = [0, 1, 2, rejected_no_pred(-1)]
    cm = np.zeros((N_CLASSES, N_CLASSES + 1), dtype=np.int64)
    for t, p in zip(yt.tolist(), yp.tolist(), strict=True):
        if p in (0, 1, 2):
            cm[t, p] += 1
        elif p == -1:
            cm[t, N_CLASSES] += 1
        else:
            raise ValueError(f"Invalid y_pred value: {p}")

    n_rejected = int((yp == -1).sum())
    per_class: dict[str, dict[str, float]] = {}
    recalls: list[float] = []
    f1s: list[float] = []
    for c_idx, cname in enumerate(CLASS_ORDER):
        tp = float(cm[c_idx, c_idx])
        fn = float(cm[c_idx, :].sum() - tp)  # Includes rejected_no_pred column!
        fp = float(cm[:, c_idx].sum() - tp)
        tn = float(n_total - tp - fn - fp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[cname] = {
            "support": int(tp + fn),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "specificity": round(spec, 6),
            "f1": round(f1, 6),
        }
        recalls.append(rec)
        f1s.append(f1)

    macro_f1 = float(np.mean(f1s))
    balanced_acc = float(np.mean(recalls))
    suspect_recall = per_class["suspect"]["recall"]
    accuracy = float(np.trace(cm[:, :N_CLASSES]) / float(n_total))

    # Secondary passed-gate diagnostic (predicted eyes only, never reported alone)
    pred_mask = yp >= 0
    passed_acc = float((yt[pred_mask] == yp[pred_mask]).mean()) if pred_mask.any() else None

    out: dict[str, Any] = {
        "n_total": n_total,
        "n_predicted": int(pred_mask.sum()),
        "n_rejected_no_pred": n_rejected,
        "macro_f1": round(macro_f1, 6),
        "balanced_accuracy": round(balanced_acc, 6),
        "suspect_recall": round(suspect_recall, 6),
        "accuracy_all_eyes": round(accuracy, 6),
        "accuracy_predicted_only_diagnostic": round(passed_acc, 6) if passed_acc is not None else None,
        "per_class": per_class,
        "confusion_matrix": {
            "rows_true": list(CLASS_ORDER),
            "cols_pred": [*list(CLASS_ORDER), "rejected_no_pred"],
            "matrix": cm.tolist(),
        },
    }

    if probs is not None:
        pr = np.asarray(probs, dtype=np.float64)
        valid_p = pred_mask & np.isfinite(pr).all(axis=1)
        n_excl = int(n_total - valid_p.sum())
        out["n_excluded_no_probs"] = n_excl

        # Risk-coverage & AURC with confidence=0.0 for rejected/no-pred and tie-averaging only (D9)
        conf = np.zeros(n_total, dtype=np.float64)
        err = np.ones(n_total, dtype=np.float64)
        if valid_p.any():
            conf[valid_p] = pr[valid_p].max(axis=1)
            err[valid_p] = (yp[valid_p] != yt[valid_p]).astype(np.float64)
        aurc_info = compute_tie_averaged_aurc(conf, err)
        out["aurc"] = aurc_info["aurc"]
        out["risk_coverage_tie_groups"] = aurc_info["tie_groups"]
        out["risk_coverage_tied_samples"] = aurc_info["tied_samples"]

        if valid_p.any():
            pv = pr[valid_p]
            yv = yt[valid_p]
            ypv = yp[valid_p]
            y_oh = np.eye(N_CLASSES, dtype=np.float64)[yv]
            brier = float(np.mean(np.sum((pv - y_oh) ** 2, axis=1)))
            ece = compute_ece_equal_width(pv.max(axis=1), (ypv == yv).astype(np.float64), n_bins=n_bins_ece)
            out["brier"] = round(brier, 6)
            out["ece_10bin"] = round(ece, 6)
            out["ovr_auc"] = compute_ovr_auc(yv, pv)
        else:
            out["brier"] = None
            out["ece_10bin"] = None
            out["ovr_auc"] = None
    return out


def compute_ece_equal_width(confidences: np.ndarray, accuracies: np.ndarray, *, n_bins: int = 10) -> float:
    """10 equal-width bins over [0, 1] per approved D13."""
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(accuracies, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += (in_bin.sum() / float(n)) * abs(float(acc[in_bin].mean()) - float(conf[in_bin].mean()))
    return float(ece)


def compute_tie_averaged_aurc(confidences: np.ndarray, errors: np.ndarray) -> dict[str, Any]:
    """Compute AURC ranking highest confidence first with exact tie-averaging (D9).

    For any group of m tied samples starting at accepted rank k, each position
    in [k+1 .. k+m] receives the group's expected error (mean of tied errors),
    matching the exact average across all m! orderings of tied samples.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    err = np.asarray(errors, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return {"aurc": None, "tie_groups": 0, "tied_samples": 0}

    # Sort descending by confidence; group exact ties
    order = np.argsort(-conf, kind="mergesort")
    sorted_conf = conf[order]
    sorted_err = err[order]

    expected_err = np.empty(n, dtype=np.float64)
    tie_groups = 0
    tied_samples = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_conf[j] == sorted_conf[i]:
            j += 1
        if j - i > 1:
            tie_groups += 1
            tied_samples += j - i
        expected_err[i:j] = float(sorted_err[i:j].mean())
        i = j

    cum_err = np.cumsum(expected_err)
    risks = cum_err / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(risks.mean())
    return {
        "aurc": round(aurc, 6),
        "tie_groups": tie_groups,
        "tied_samples": tied_samples,
    }


def compute_ovr_auc(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float | None]:
    """One-vs-rest ROC AUC per class and macro average (using pure rank-sum / Mann-Whitney U)."""
    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)
    per_c: dict[str, float | None] = {}
    vals: list[float] = []
    for c_idx, cname in enumerate(CLASS_ORDER):
        y_bin = (yt == c_idx).astype(np.int64)
        n_pos = int(y_bin.sum())
        n_neg = len(y_bin) - n_pos
        if n_pos == 0 or n_neg == 0:
            per_c[cname] = None
            continue
        scores = pr[:, c_idx]
        # Average ranks for ties
        order = np.argsort(scores, kind="mergesort")
        s_sorted = scores[order]
        ranks = np.empty(len(scores), dtype=np.float64)
        i = 0
        while i < len(scores):
            j = i + 1
            while j < len(scores) and s_sorted[j] == s_sorted[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        pos_rank_sum = float(ranks[y_bin == 1].sum())
        auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
        per_c[cname] = round(auc, 6)
        vals.append(auc)
    per_c["macro"] = round(float(np.mean(vals)), 6) if vals else None
    return per_c


def patient_level_bootstrap(
    per_seed_records: dict[str, list[dict[str, Any]]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Master Plan §6: 2,000 patient-level bootstrap resamples; compute per seed then average."""
    seed_keys = sorted(per_seed_records.keys())
    first_recs = per_seed_records[seed_keys[0]]
    by_patient_indices: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(first_recs):
        by_patient_indices[r["patient_id"]].append(idx)
    patients = sorted(by_patient_indices.keys())

    # Pre-index per seed aligned on identical image_id order
    id_order = [r["image_id"] for r in first_recs]
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sk in seed_keys:
        by_id = {r["image_id"]: r for r in per_seed_records[sk]}
        yt = np.array([int(by_id[iid]["label_raw"]) for iid in id_order], dtype=np.int64)
        yp = np.array([int(by_id[iid]["y_pred"]) for iid in id_order], dtype=np.int64)
        pr = np.array(
            [
                by_id[iid]["probs"] if by_id[iid]["probs"] is not None else [math.nan, math.nan, math.nan]
                for iid in id_order
            ],
            dtype=np.float64,
        )
        arrays[sk] = (yt, yp, pr)

    rng = np.random.default_rng(seed)
    boot_macro_f1: list[float] = []
    boot_suspect_rec: list[float] = []
    boot_bal_acc: list[float] = []
    boot_aurc: list[float] = []

    pat_lists = [by_patient_indices[p] for p in patients]
    n_pats = len(patients)
    for _ in range(n_resamples):
        drawn = rng.integers(0, n_pats, size=n_pats)
        idxs = np.array([i for p_idx in drawn for i in pat_lists[int(p_idx)]], dtype=np.int64)
        mf1_s, sr_s, ba_s, au_s = [], [], [], []
        for sk in seed_keys:
            yt, yp, pr = arrays[sk]
            m = compute_classification_metrics(yt[idxs], yp[idxs], pr[idxs])
            mf1_s.append(m["macro_f1"])
            sr_s.append(m["suspect_recall"])
            ba_s.append(m["balanced_accuracy"])
            if m.get("aurc") is not None:
                au_s.append(m["aurc"])
        boot_macro_f1.append(float(np.mean(mf1_s)))
        boot_suspect_rec.append(float(np.mean(sr_s)))
        boot_bal_acc.append(float(np.mean(ba_s)))
        if au_s:
            boot_aurc.append(float(np.mean(au_s)))

    def _ci(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 6),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        }

    return {
        "macro_f1": _ci(boot_macro_f1),
        "suspect_recall": _ci(boot_suspect_rec),
        "balanced_accuracy": _ci(boot_bal_acc),
        "aurc": _ci(boot_aurc),
    }
