"""WP7 runner: B0, B1, M1, M2, C1 (20 perms), R1, and G4 evaluation (§§5.3, 6, 9; D5, D9, D13, D23).

Reads:
- WP4 inner_oof/ and outer_preds/ JSONs for seeds [11, 22, 33]
- WP6 anatomy_features.json (K=16 TTA features)
- PAPILA splits JSON (strictly to attach inner_fold group IDs; verifies exact fold_hash)

Because G3 FAILED (D23, accepted with no retry per D4):
- M1 and M2 are strictly labelled EXPLORATORY.
- G4 CANNOT claim improvement regardless of bootstrap CI or C1 percentile.
- B1 is the shipped model bundle path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from glaucotrust.evaluation.metrics import compute_classification_metrics
from glaucotrust.fusion.pipeline import (
    compute_r1_referral_comparison,
    evaluate_paired_bootstrap_diff,
    run_fusion_fold,
    shuffle_patient_uncertainty,
    summarize_experiment,
    verify_no_patient_leakage,
)

EXPECTED_FOLD_HASH = "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95"


def _attach_anatomy(
    pred_rows: list[dict[str, Any]],
    anat_by_id: dict[str, dict[str, Any]],
    inner_fold_map: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    out = []
    for r in pred_rows:
        iid = r["image_id"]
        a = anat_by_id[iid]
        item = {
            "image_id": iid,
            "patient_id": r["patient_id"],
            "label_raw": int(r["label_raw"]),
            "logits": r.get("logits"),
            "probs": r.get("probs"),
            "y_pred": int(r["y_pred"]),
            "rejected_reason": r.get("rejected_reason"),
            "anatomy_available": bool(a["available"]),
            "vcdr_mean": a["vcdr_mean"],
            "vcdr_std": a["vcdr_std"],
            "vcdr_q05": a["vcdr_q05"],
            "vcdr_q95": a["vcdr_q95"],
            "valid_rate": a["valid_rate"],
        }
        if inner_fold_map is not None:
            item["inner_fold"] = int(inner_fold_map[iid])
        out.append(item)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run WP7 fusion suite (B0, B1, M1, M2, C1, R1, G4).")
    parser.add_argument("--wp4-dir", type=Path, required=True, help="Root containing inner_oof/ and outer_preds/.")
    parser.add_argument("--anatomy-json", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-calibration-json", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--c1-permutations", type=int, default=20)
    parser.add_argument("--n-resamples", type=int, default=2000)
    args = parser.parse_args(argv)

    splits_data = json.loads(args.splits_json.read_text(encoding="utf-8"))
    actual_fh = splits_data["fold_hash"]
    if actual_fh != EXPECTED_FOLD_HASH:
        raise RuntimeError(f"fold_hash mismatch! got={actual_fh} expected={EXPECTED_FOLD_HASH}")

    anat_data = json.loads(args.anatomy_json.read_text(encoding="utf-8"))
    anat_by_id = {r["image_id"]: r for r in anat_data["rows"]}

    # Collect per-(seed, outer_fold) merged datasets
    fold_bundles: dict[tuple[int, int], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    b1_by_seed: dict[str, list[dict[str, Any]]] = {}

    for seed in args.seeds:
        sk = f"s{seed}"
        seed_splits = splits_data["seeds"][str(seed)]
        b1_recs: list[dict[str, Any]] = []
        for of in range(5):
            oof_path = args.wp4_dir / "inner_oof" / f"{sk}_o{of}_inner_oof.json"
            out_path = args.wp4_dir / "outer_preds" / f"{sk}_o{of}_outer_preds.json"
            oof_data = json.loads(oof_path.read_text(encoding="utf-8"))
            out_data = json.loads(out_path.read_text(encoding="utf-8"))

            # Map patient_id -> inner_fold for this outer fold
            of_key = str(of)
            inner_map_pat = seed_splits["inner_folds"][of_key]
            inner_fold_by_img = {
                r["image_id"]: int(inner_map_pat[r["patient_id"]]) for r in oof_data["predictions"]
            }
            tr_rows = _attach_anatomy(oof_data["predictions"], anat_by_id, inner_fold_by_img)
            te_rows = _attach_anatomy(out_data["predictions"], anat_by_id)
            verify_no_patient_leakage(tr_rows, te_rows, ctx=f"{sk}_o{of}")
            fold_bundles[(seed, of)] = (tr_rows, te_rows)
            b1_recs.extend(te_rows)
        b1_by_seed[sk] = sorted(b1_recs, key=lambda r: r["image_id"])

    # Run B0, M1, M2
    results_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {"B1": b1_by_seed}
    fallback_counts: dict[str, int] = {}
    fold_diagnostics: dict[str, list[dict[str, Any]]] = {}
    for mode in ("B0", "M1", "M2"):
        by_seed: dict[str, list[dict[str, Any]]] = {}
        fb = 0
        diags = []
        for seed in args.seeds:
            sk = f"s{seed}"
            recs = []
            for of in range(5):
                tr_rows, te_rows = fold_bundles[(seed, of)]
                res = run_fusion_fold(inner_oof_rows=tr_rows, outer_test_rows=te_rows, mode=mode)
                recs.extend(res["predictions"])
                fb += int(res["n_fallback"])
                diags.append(
                    {
                        "seed": seed,
                        "outer_fold": of,
                        "best_c": res["best_c"],
                        "fusion_temperature": res["fusion_temperature"],
                        "visual_temperature": res["visual_temperature"],
                        "fusion_threshold": res["fusion_threshold"],
                        "visual_threshold": res["visual_threshold"],
                        "n_fallback": res["n_fallback"],
                        "n_train_available": res["n_train_available"],
                        "n_test_available": res["n_test_available"],
                    }
                )
            by_seed[sk] = sorted(recs, key=lambda r: r["image_id"])
        results_by_mode[mode] = by_seed
        fallback_counts[mode] = fb
        fold_diagnostics[mode] = diags

    # Check identical eye set across all models (§9 WP7)
    ref_ids = [r["image_id"] for r in results_by_mode["B1"][f"s{args.seeds[0]}"]]
    for mode, sd in results_by_mode.items():
        for sk, recs in sd.items():
            assert [r["image_id"] for r in recs] == ref_ids, f"Eye-set mismatch in {mode}/{sk}"

    # C1: 20 permutations shuffling uncertainty across patients (train & test separately)
    rng = np.random.default_rng(42)
    c1_macro_f1s: list[float] = []
    c1_aurcs: list[float] = []
    for _perm_i in range(args.c1_permutations):
        p_mf1s, p_aurcs = [], []
        for seed in args.seeds:
            recs = []
            for of in range(5):
                tr_rows, te_rows = fold_bundles[(seed, of)]
                # Replace missing values temporarily for unavailable rows (excluded inside run_fusion_fold)
                def _safe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
                    out = []
                    for r in rows:
                        rc = dict(r)
                        for k in ("vcdr_std", "vcdr_q05", "vcdr_q95", "valid_rate"):
                            if rc.get(k) is None:
                                rc[k] = 0.0
                        out.append(rc)
                    return out
                tr_s = _safe(tr_rows)
                te_s = _safe(te_rows)
                u_tr = shuffle_patient_uncertainty(tr_s, rng=rng)
                u_te = shuffle_patient_uncertainty(te_s, rng=rng)
                res = run_fusion_fold(
                    inner_oof_rows=tr_rows,
                    outer_test_rows=te_rows,
                    mode="M2",
                    uncert_tr_override=u_tr,
                    uncert_te_override=u_te,
                )
                recs.extend(res["predictions"])
            yt = np.array([int(r["label_raw"]) for r in recs], dtype=np.int64)
            yp = np.array([int(r["y_pred"]) for r in recs], dtype=np.int64)
            pr = np.array(
                [r["probs"] if r.get("probs") is not None else [np.nan, np.nan, np.nan] for r in recs],
                dtype=np.float64,
            )
            mm = compute_classification_metrics(yt, yp, pr)
            p_mf1s.append(mm["macro_f1"])
            if mm.get("aurc") is not None:
                p_aurcs.append(mm["aurc"])
        c1_macro_f1s.append(float(np.mean(p_mf1s)))
        c1_aurcs.append(float(np.mean(p_aurcs)))

    c1_p95 = float(np.percentile(c1_macro_f1s, 95))

    # Summarize all models with 2,000 patient-level bootstrap resamples
    summaries = {
        mode: summarize_experiment(sd, n_resamples=args.n_resamples, seed=42)
        for mode, sd in results_by_mode.items()
    }
    diff_m2_m1 = evaluate_paired_bootstrap_diff(
        results_by_mode["M2"], results_by_mode["M1"], n_resamples=args.n_resamples, seed=42
    )
    diff_m2_b1 = evaluate_paired_bootstrap_diff(
        results_by_mode["M2"], results_by_mode["B1"], n_resamples=args.n_resamples, seed=42
    )
    diff_m1_b1 = evaluate_paired_bootstrap_diff(
        results_by_mode["M1"], results_by_mode["B1"], n_resamples=args.n_resamples, seed=42
    )

    # R1 referral comparison on M2 (exploratory) and B1
    r1_m2 = compute_r1_referral_comparison(results_by_mode["M2"])

    # Aggregate median visual temperature & threshold for B1 bundle calibration.json
    vis_temps = [d["visual_temperature"] for d in fold_diagnostics["M1"]]
    vis_thrs = [d["visual_threshold"] for d in fold_diagnostics["M1"]]
    cal_payload = {
        "schema_version": "1.0.0",
        "bundle_model_path": "B1",
        "source": "WP7 cross-fitted inner-OOF median across 15 (seed, outer_fold) runs",
        "visual_only": {
            "temperature": round(float(np.median(vis_temps)), 6),
            "max_prob_threshold_80pct": round(float(np.median(vis_thrs)), 6),
            "target_coverage": 0.80,
        },
        "fusion_exploratory_only": {
            "temperature": round(float(np.median([d["fusion_temperature"] for d in fold_diagnostics["M2"]])), 6),
            "max_prob_threshold_80pct": round(float(np.median([d["fusion_threshold"] for d in fold_diagnostics["M2"]])), 6),
        },
        "g3_passed": False,
    }
    args.output_calibration_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_calibration_json.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")

    # Majority-class baseline sanity reference
    sample_yt = np.array([int(r["label_raw"]) for r in results_by_mode["B1"][f"s{args.seeds[0]}"]], dtype=np.int64)
    maj_cls = Counter(sample_yt.tolist()).most_common(1)[0][0]
    maj_mf1 = compute_classification_metrics(sample_yt, np.full_like(sample_yt, maj_cls))["macro_f1"]

    m2_mf1 = summaries["M2"]["mean_across_seeds"]["macro_f1"]
    g4_result = {
        "g3_passed": False,
        "m2_minus_m1_ci95_excludes_zero": diff_m2_m1["excludes_zero"],
        "m2_beats_c1_p95": m2_mf1 > c1_p95,
        "g4_claim_improvement": False,  # Hard-blocked because G3 failed (D23, Master Plan §9 G4)
        "verdict": "NEUTRAL_OR_NEGATIVE_G3_FAILED",
        "shipped_bundle_model_path": "B1",
    }

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "task": "wp7_fusion_suite",
        "fold_hash": actual_fh,
        "anatomy_features_hash": anat_data["features_hash"],
        "g3_status": "FAIL_ACCEPTED_NO_RETRY_D4",
        "exploratory_label_note": "M1 and M2 are strictly EXPLORATORY because G3 failed (D23). Anatomy reported negative.",
        "n_eyes_per_seed": len(ref_ids),
        "n_anatomy_available": int(anat_data["n_available"]),
        "n_anatomy_unavailable": int(anat_data["n_unavailable"]),
        "fallback_counts_across_3_seeds": fallback_counts,
        "majority_class_macro_f1": maj_mf1,
        "models": {
            mode: {
                "mean_across_seeds": s["mean_across_seeds"],
                "bootstrap_2000": s["bootstrap_2000"],
                "per_seed_macro_f1": {sk: m["macro_f1"] for sk, m in s["per_seed_metrics"].items()},
                "per_seed_suspect_recall": {sk: m["suspect_recall"] for sk, m in s["per_seed_metrics"].items()},
                "per_seed_aurc": {sk: m["aurc"] for sk, m in s["per_seed_metrics"].items()},
                "per_seed_ece_10bin": {sk: m["ece_10bin"] for sk, m in s["per_seed_metrics"].items()},
                "per_seed_brier": {sk: m["brier"] for sk, m in s["per_seed_metrics"].items()},
                "per_seed_ovr_auc": {sk: m["ovr_auc"] for sk, m in s["per_seed_metrics"].items()},
                "confusion_matrix_s11": s["per_seed_metrics"][f"s{args.seeds[0]}"]["confusion_matrix"],
                "per_class_s11": s["per_seed_metrics"][f"s{args.seeds[0]}"]["per_class"],
            }
            for mode, s in summaries.items()
        },
        "paired_bootstrap_diffs_macro_f1": {
            "M2_minus_M1": diff_m2_m1,
            "M2_minus_B1": diff_m2_b1,
            "M1_minus_B1": diff_m1_b1,
        },
        "c1_shuffled_control": {
            "permutations": args.c1_permutations,
            "macro_f1_mean": round(float(np.mean(c1_macro_f1s)), 6),
            "macro_f1_std": round(float(np.std(c1_macro_f1s, ddof=0)), 6),
            "macro_f1_p95": round(c1_p95, 6),
            "aurc_mean": round(float(np.mean(c1_aurcs)), 6),
            "all_perm_macro_f1s": [round(x, 6) for x in c1_macro_f1s],
        },
        "r1_referral_comparison_m2_exploratory": r1_m2,
        "g4_evaluation": g4_result,
        "fold_diagnostics": fold_diagnostics,
    }
    report["result_sha256"] = hashlib.sha256(
        json.dumps(
            {m: report["models"][m]["mean_across_seeds"] for m in report["models"]},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest().upper()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "mean_macro_f1": {m: report["models"][m]["mean_across_seeds"]["macro_f1"] for m in report["models"]},
        "c1_p95": round(c1_p95, 6),
        "M2_minus_M1": diff_m2_m1,
        "g4": g4_result,
        "r1": r1_m2,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
