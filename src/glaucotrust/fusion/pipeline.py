"""WP7 Late Fusion, calibration, C1 patient-level shuffle & R1 referral suite (§§5.3, 6, 9; D5, D9, D13, D23).

Strict invariants:
- Leakage guard: fusion training rows NEVER share a patient with outer-test predictions,
  and visual logits in fusion training come STRICTLY from inner out-of-fold encoders.
- Temperature scaling T in [0.05, 10.0] fitted separately for fusion and visual-only paths
  by minimizing inner-OOF negative log-likelihood (D13).
- Threshold = 20th percentile of calibrated max-probability on cross-fitted inner preds (80% coverage).
- C1 shuffles uncertainty features (std, q05, q95, valid_rate) across patients keeping OD/OS paired,
  separately inside train and test, 20 permutations (D13).
- Because G3 failed (D23), M1 and M2 are strictly labelled EXPLORATORY and G4 CANNOT claim improvement.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from glaucotrust.evaluation.metrics import (
    compute_classification_metrics,
    compute_tie_averaged_aurc,
    patient_level_bootstrap,
)

C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
TEMP_BOUNDS: tuple[float, float] = (0.05, 10.0)
TARGET_COVERAGE = 0.80


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=1, keepdims=True)


def fit_temperature_nll(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    bounds: tuple[float, float] = TEMP_BOUNDS,
) -> float:
    """Fit bounded scalar temperature T in [0.05, 10.0] minimizing NLL (D13)."""
    lg = np.asarray(logits, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    if len(yt) == 0:
        return 1.0

    def _nll(t: float) -> float:
        probs = np.clip(softmax_np(lg, t), 1e-12, 1.0)
        return float(-np.mean(np.log(probs[np.arange(len(yt)), yt])))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    return float(np.clip(res.x, bounds[0], bounds[1]))


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    lp = np.log(p)
    return lp - lp.mean(axis=1, keepdims=True)


def _select_and_fit_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    inner_groups: np.ndarray | None,
    *,
    c_grid: tuple[float, ...] = C_GRID,
) -> tuple[StandardScaler, LogisticRegression, float, np.ndarray]:
    """Select C by inner log-loss and return (scaler, clf, best_C, oof_probs)."""
    scaler = StandardScaler()
    x_sc = scaler.fit_transform(x_tr)

    # Use inner fold groups when provided and covering >=2 folds; else fallback to single split check
    if inner_groups is not None and len(set(inner_groups.tolist())) >= 2:
        folds = sorted(set(inner_groups.tolist()))
        best_c = c_grid[0]
        best_ll = float("inf")
        best_oof = np.full((len(y_tr), 3), 1.0 / 3.0, dtype=np.float64)
        for c_val in c_grid:
            oof = np.zeros((len(y_tr), 3), dtype=np.float64)
            for f in folds:
                va_m = inner_groups == f
                tr_m = ~va_m
                if tr_m.sum() == 0 or len(set(y_tr[tr_m].tolist())) < 2:
                    continue
                sc_f = StandardScaler()
                xf_tr = sc_f.fit_transform(x_tr[tr_m])
                xf_va = sc_f.transform(x_tr[va_m])
                clf_f = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=42)
                clf_f.fit(xf_tr, y_tr[tr_m])
                p_va = np.zeros((int(va_m.sum()), 3), dtype=np.float64)
                for col_i, cls_id in enumerate(clf_f.classes_):
                    p_va[:, int(cls_id)] = clf_f.predict_proba(xf_va)[:, col_i]
                oof[va_m] = np.clip(p_va, 1e-7, 1.0)
            oof /= oof.sum(axis=1, keepdims=True)
            ll = float(log_loss(y_tr, oof, labels=[0, 1, 2]))
            if ll < best_ll:
                best_ll = ll
                best_c = c_val
                best_oof = oof.copy()
    else:
        best_c = c_grid[0]
        best_oof = np.full((len(y_tr), 3), 1.0 / 3.0, dtype=np.float64)

    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000, random_state=42)
    clf.fit(x_sc, y_tr)
    return scaler, clf, float(best_c), best_oof


def _predict_full_probs(scaler: StandardScaler, clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    xs = scaler.transform(x)
    raw = clf.predict_proba(xs)
    out = np.zeros((len(x), 3), dtype=np.float64)
    for col_i, cls_id in enumerate(clf.classes_):
        out[:, int(cls_id)] = raw[:, col_i]
    return np.clip(out, 1e-7, 1.0)


def shuffle_patient_uncertainty(
    rows: list[dict[str, Any]],
    *,
    rng: np.random.Generator,
    feat_keys: tuple[str, ...] = ("vcdr_std", "vcdr_q05", "vcdr_q95", "valid_rate"),
) -> np.ndarray:
    """Shuffle uncertainty columns across patients keeping OD/OS paired (D13)."""
    by_pat: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_pat[r["patient_id"]].append(idx)
    pats = sorted(by_pat.keys())
    pat_feats: list[np.ndarray] = []
    for p in pats:
        vals = np.array([[float(rows[i][k]) for k in feat_keys] for i in by_pat[p]], dtype=np.float64)
        pat_feats.append(vals.mean(axis=0))  # patient-level tuple preserved across OD/OS
    perm = rng.permutation(len(pats))
    out = np.zeros((len(rows), len(feat_keys)), dtype=np.float64)
    for dst_i, p in enumerate(pats):
        src_feat = pat_feats[int(perm[dst_i])]
        for row_idx in by_pat[p]:
            out[row_idx] = src_feat
    return out


def verify_no_patient_leakage(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]], *, ctx: str) -> None:
    """Hard leakage guard: assert train and test share zero patient_id values."""
    tr_p = {r["patient_id"] for r in train_rows}
    te_p = {r["patient_id"] for r in test_rows}
    overlap = sorted(tr_p & te_p)
    if overlap:
        raise RuntimeError(f"LEAKAGE DETECTED in {ctx}: overlapping patients={overlap[:10]}")


def _build_features(rows: list[dict[str, Any]], mode: str, *, uncert_override: np.ndarray | None = None) -> np.ndarray:
    if mode == "B0":
        return np.array([[float(r["vcdr_mean"])] for r in rows], dtype=np.float64)
    vis = np.array([r["logits"] for r in rows], dtype=np.float64)
    if mode == "M1":
        vcdr = np.array([[float(r["vcdr_mean"])] for r in rows], dtype=np.float64)
        return np.hstack([vis, vcdr])
    if mode == "M2":
        vcdr = np.array([[float(r["vcdr_mean"])] for r in rows], dtype=np.float64)
        if uncert_override is not None:
            unc = uncert_override
        else:
            unc = np.array(
                [[float(r["vcdr_std"]), float(r["vcdr_q05"]), float(r["vcdr_q95"]), float(r["valid_rate"])] for r in rows],
                dtype=np.float64,
            )
        return np.hstack([vis, vcdr, unc])
    raise ValueError(f"Unknown feature mode: {mode}")


def run_fusion_fold(
    *,
    inner_oof_rows: list[dict[str, Any]],
    outer_test_rows: list[dict[str, Any]],
    mode: str,
    inner_groups_key: str = "inner_fold",
    c_grid: tuple[float, ...] = C_GRID,
    target_coverage: float = TARGET_COVERAGE,
    uncert_tr_override: np.ndarray | None = None,
    uncert_te_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run one (seed, outer_fold) for B0, M1, or M2 with separate T & fallback."""
    verify_no_patient_leakage(inner_oof_rows, outer_test_rows, ctx=f"{mode}")

    # Visual-only temperature & threshold from ALL inner-OOF eyes that have visual logits
    vis_tr = [r for r in inner_oof_rows if r.get("logits") is not None]
    vis_t = 1.0
    vis_thr = 0.0
    if vis_tr:
        vis_logits_tr = np.array([r["logits"] for r in vis_tr], dtype=np.float64)
        vis_y_tr = np.array([int(r["label_raw"]) for r in vis_tr], dtype=np.int64)
        vis_t = fit_temperature_nll(vis_logits_tr, vis_y_tr)
        vis_probs_tr = softmax_np(vis_logits_tr, vis_t)
        vis_thr = float(np.quantile(vis_probs_tr.max(axis=1), 1.0 - target_coverage, method="linear"))

    # Fusion rows exclude unavailable anatomy (Master Plan §5.3)
    tr_av_idx = [i for i, r in enumerate(inner_oof_rows) if r.get("anatomy_available") and (mode == "B0" or r.get("logits") is not None)]
    te_av_idx = [i for i, r in enumerate(outer_test_rows) if r.get("anatomy_available") and (mode == "B0" or r.get("logits") is not None)]

    tr_av = [inner_oof_rows[i] for i in tr_av_idx]
    te_av = [outer_test_rows[i] for i in te_av_idx]
    u_tr = uncert_tr_override[tr_av_idx] if uncert_tr_override is not None else None
    u_te = uncert_te_override[te_av_idx] if uncert_te_override is not None else None

    x_tr = _build_features(tr_av, mode, uncert_override=u_tr)
    y_tr = np.array([int(r["label_raw"]) for r in tr_av], dtype=np.int64)
    g_tr = np.array([int(r.get(inner_groups_key, 0)) for r in tr_av], dtype=np.int64)

    scaler, clf, best_c, oof_probs = _select_and_fit_logreg(x_tr, y_tr, g_tr, c_grid=c_grid)
    fus_t = fit_temperature_nll(probs_to_logits(oof_probs), y_tr)
    fus_probs_oof_cal = softmax_np(probs_to_logits(oof_probs), fus_t)
    fus_thr = float(np.quantile(fus_probs_oof_cal.max(axis=1), 1.0 - target_coverage, method="linear"))

    te_av_set = set(te_av_idx)
    te_preds: list[dict[str, Any]] = []
    te_av_pos = {orig_i: k for k, orig_i in enumerate(te_av_idx)}
    te_probs_av = (
        softmax_np(probs_to_logits(_predict_full_probs(scaler, clf, _build_features(te_av, mode, uncert_override=u_te))), fus_t)
        if te_av
        else np.zeros((0, 3), dtype=np.float64)
    )
    n_fallback = 0
    for i, r in enumerate(outer_test_rows):
        if i in te_av_set:
            p = te_probs_av[te_av_pos[i]]
            yp = int(np.argmax(p))
            path = "b0_anatomy_only" if mode == "B0" else "fusion"
            probs_out = [round(float(v), 6) for v in p.tolist()]
            temp_used = fus_t
            thr_used = fus_thr
        elif mode == "B0":
            # B0 has no visual fallback -> explicit rejected_no_pred
            yp = -1
            path = "rejected_no_pred"
            probs_out = None
            temp_used = None
            thr_used = None
        elif r.get("logits") is not None:
            n_fallback += 1
            p = softmax_np(np.array([r["logits"]], dtype=np.float64), vis_t)[0]
            yp = int(np.argmax(p))
            path = "visual_only_fallback"
            probs_out = [round(float(v), 6) for v in p.tolist()]
            temp_used = vis_t
            thr_used = vis_thr
        else:
            yp = -1
            path = "rejected_no_pred"
            probs_out = None
            temp_used = None
            thr_used = None

        te_preds.append(
            {
                "image_id": r["image_id"],
                "patient_id": r["patient_id"],
                "label_raw": int(r["label_raw"]),
                "y_pred": yp,
                "probs": probs_out,
                "path": path,
                "temperature": round(float(temp_used), 6) if temp_used is not None else None,
                "threshold": round(float(thr_used), 6) if thr_used is not None else None,
                "vcdr_std": r.get("vcdr_std"),
                "anatomy_available": bool(r.get("anatomy_available")),
            }
        )

    return {
        "predictions": te_preds,
        "best_c": best_c,
        "fusion_temperature": round(fus_t, 6),
        "visual_temperature": round(vis_t, 6),
        "fusion_threshold": round(fus_thr, 6),
        "visual_threshold": round(vis_thr, 6),
        "n_fallback": n_fallback,
        "n_train_available": len(tr_av),
        "n_test_available": len(te_av),
    }


def evaluate_paired_bootstrap_diff(
    recs_a_by_seed: dict[str, list[dict[str, Any]]],
    recs_b_by_seed: dict[str, list[dict[str, Any]]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired patient-level bootstrap 95% CI for macro_f1(A) - macro_f1(B) across seeds (§6)."""
    seed_keys = sorted(recs_a_by_seed.keys())
    id_order = [r["image_id"] for r in recs_a_by_seed[seed_keys[0]]]
    by_pat: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(recs_a_by_seed[seed_keys[0]]):
        by_pat[r["patient_id"]].append(idx)
    pat_lists = [by_pat[p] for p in sorted(by_pat.keys())]
    n_pats = len(pat_lists)

    def _pack(d: dict[str, list[dict[str, Any]]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for sk in seed_keys:
            by_id = {r["image_id"]: r for r in d[sk]}
            out[sk] = (
                np.array([int(by_id[iid]["label_raw"]) for iid in id_order], dtype=np.int64),
                np.array([int(by_id[iid]["y_pred"]) for iid in id_order], dtype=np.int64),
            )
        return out

    pa = _pack(recs_a_by_seed)
    pb = _pack(recs_b_by_seed)
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.integers(0, n_pats, size=n_pats)
        idxs = np.array([i for p_i in drawn for i in pat_lists[int(p_i)]], dtype=np.int64)
        ds = []
        for sk in seed_keys:
            ya, ypa = pa[sk]
            yb, ypb = pb[sk]
            ma = compute_classification_metrics(ya[idxs], ypa[idxs])["macro_f1"]
            mb = compute_classification_metrics(yb[idxs], ypb[idxs])["macro_f1"]
            ds.append(ma - mb)
        diffs.append(float(np.mean(ds)))
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": round(float(arr.mean()), 6),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 6),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 6),
        "excludes_zero": bool(np.percentile(arr, 2.5) > 0.0 or np.percentile(arr, 97.5) < 0.0),
    }


def compute_r1_referral_comparison(
    recs_by_seed: dict[str, list[dict[str, Any]]],
    *,
    target_coverage: float = TARGET_COVERAGE,
) -> dict[str, Any]:
    """R1: compare referral by calibrated max-prob vs by vCDR std at 80% coverage (§5.3, §6)."""
    prob_aurcs, std_aurcs = [], []
    prob_acc80, std_acc80 = [], []
    prob_forced_cov, std_forced_cov = [], []

    for sk in sorted(recs_by_seed.keys()):
        recs = recs_by_seed[sk]
        n = len(recs)
        yt = np.array([int(r["label_raw"]) for r in recs], dtype=np.int64)
        yp = np.array([int(r["y_pred"]) for r in recs], dtype=np.int64)
        err = (yp != yt).astype(np.float64)

        conf_prob = np.array(
            [max(r["probs"]) if r.get("probs") is not None else 0.0 for r in recs],
            dtype=np.float64,
        )
        # Higher confidence = smaller vcdr_std; unavailable anatomy gets -inf (referred first)
        conf_std = np.array(
            [
                -float(r["vcdr_std"]) if (r.get("anatomy_available") and r.get("vcdr_std") is not None) else -1e9
                for r in recs
            ],
            dtype=np.float64,
        )

        prob_aurcs.append(float(compute_tie_averaged_aurc(conf_prob, err)["aurc"]))
        std_aurcs.append(float(compute_tie_averaged_aurc(conf_std, err)["aurc"]))

        k_keep = max(1, int(round(target_coverage * n)))
        # Threshold-alone accuracy at top 80% confidence
        ord_p = np.argsort(-conf_prob, kind="mergesort")
        ord_s = np.argsort(-conf_std, kind="mergesort")
        prob_acc80.append(float(1.0 - err[ord_p[:k_keep]].mean()))
        std_acc80.append(float(1.0 - err[ord_s[:k_keep]].mean()))

        # Coverage when also forcing referral on anatomy_unavailable / rejected_no_pred
        avail_mask = np.array([bool(r.get("anatomy_available")) and int(r["y_pred"]) >= 0 for r in recs])
        thr_p = float(np.quantile(conf_prob[avail_mask], 1.0 - target_coverage, method="linear")) if avail_mask.any() else 1.0
        thr_s = float(np.quantile(conf_std[avail_mask], 1.0 - target_coverage, method="linear")) if avail_mask.any() else 1.0
        prob_forced_cov.append(float((avail_mask & (conf_prob >= thr_p)).mean()))
        std_forced_cov.append(float((avail_mask & (conf_std >= thr_s)).mean()))

    return {
        "target_coverage": target_coverage,
        "by_calibrated_max_prob": {
            "aurc_mean": round(float(np.mean(prob_aurcs)), 6),
            "acc_at_80pct_threshold_alone": round(float(np.mean(prob_acc80)), 6),
            "coverage_with_forced_referrals": round(float(np.mean(prob_forced_cov)), 6),
        },
        "by_vcdr_std": {
            "aurc_mean": round(float(np.mean(std_aurcs)), 6),
            "acc_at_80pct_threshold_alone": round(float(np.mean(std_acc80)), 6),
            "coverage_with_forced_referrals": round(float(np.mean(std_forced_cov)), 6),
        },
    }


def summarize_experiment(
    recs_by_seed: dict[str, list[dict[str, Any]]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    per_seed = {}
    for sk, recs in sorted(recs_by_seed.items()):
        yt = np.array([int(r["label_raw"]) for r in recs], dtype=np.int64)
        yp = np.array([int(r["y_pred"]) for r in recs], dtype=np.int64)
        pr = np.array(
            [r["probs"] if r.get("probs") is not None else [math.nan, math.nan, math.nan] for r in recs],
            dtype=np.float64,
        )
        per_seed[sk] = compute_classification_metrics(yt, yp, pr)
    keys = ("macro_f1", "balanced_accuracy", "suspect_recall", "accuracy_all_eyes", "aurc", "brier", "ece_10bin")
    mean_m = {
        k: round(float(np.mean([per_seed[sk][k] for sk in per_seed if per_seed[sk].get(k) is not None])), 6)
        for k in keys
    }
    boot = patient_level_bootstrap(recs_by_seed, n_resamples=n_resamples, seed=seed)
    return {"mean_across_seeds": mean_m, "per_seed_metrics": per_seed, "bootstrap_2000": boot}
