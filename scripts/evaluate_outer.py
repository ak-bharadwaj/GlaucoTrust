"""WP4 outer-test evaluator with append-only reports/test_ledger.csv (Master Plan §2 Rule 5, D9, D14).

The ONLY authorized script for scoring outer-test fold predictions.
Appends timestamp_utc, git_commit, config_hash, split_hash, model_id, reason to
reports/test_ledger.csv and NEVER deletes or overwrites existing ledger rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from glaucotrust.evaluation.metrics import compute_classification_metrics, patient_level_bootstrap

LEDGER_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "git_commit",
    "model_id",
    "config_hash",
    "split_hash",
    "seeds",
    "n_eyes_per_seed",
    "reason",
    "output_json",
)


def append_test_ledger(
    ledger_path: Path,
    *,
    git_commit: str,
    model_id: str,
    config_hash: str,
    split_hash: str,
    seeds: str,
    n_eyes_per_seed: int,
    reason: str,
    output_json: str,
) -> None:
    """Strictly append-only writer for reports/test_ledger.csv (never deletes rows)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    exists = ledger_path.is_file() and ledger_path.stat().st_size > 0
    if exists:
        with ledger_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if tuple(header or ()) != LEDGER_COLUMNS:
                raise RuntimeError(f"Refusing to modify ledger with unexpected header: {header}")
    with ledger_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(LEDGER_COLUMNS))
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "git_commit": git_commit,
                "model_id": model_id,
                "config_hash": config_hash,
                "split_hash": split_hash,
                "seeds": seeds,
                "n_eyes_per_seed": n_eyes_per_seed,
                "reason": reason,
                "output_json": output_json,
            }
        )


def score_outer_predictions(
    *,
    outer_preds_dir: Path,
    model_id: str,
    seeds: list[int],
    n_resamples: int = 2000,
    expected_eyes: int = 488,
) -> dict[str, Any]:
    per_seed_records: dict[str, list[dict[str, Any]]] = {}
    per_seed_metrics: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        sk = f"s{seed}"
        recs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for of in range(5):
            fpath = outer_preds_dir / f"{sk}_o{of}_outer_preds.json"
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing outer prediction file: {fpath}")
            data = json.loads(fpath.read_text(encoding="utf-8"))
            for p in data["predictions"]:
                iid = p["image_id"]
                if iid in seen:
                    raise RuntimeError(f"Duplicate outer-test eye {iid} in seed {sk}")
                seen.add(iid)
                recs.append(p)
        if len(recs) != expected_eyes:
            raise RuntimeError(f"Seed {sk}: expected {expected_eyes} outer-test eyes, got {len(recs)}")
        recs = sorted(recs, key=lambda r: r["image_id"])
        per_seed_records[sk] = recs

        yt = np.array([int(r["label_raw"]) for r in recs], dtype=np.int64)
        yp = np.array([int(r["y_pred"]) for r in recs], dtype=np.int64)
        pr = np.array(
            [r["probs"] if r["probs"] is not None else [np.nan, np.nan, np.nan] for r in recs],
            dtype=np.float64,
        )
        per_seed_metrics[sk] = compute_classification_metrics(yt, yp, pr)

    # Majority-class baseline macro-F1 (for G2 check)
    sample_yt = np.array([int(r["label_raw"]) for r in per_seed_records[f"s{seeds[0]}"]], dtype=np.int64)
    maj_class = Counter(sample_yt.tolist()).most_common(1)[0][0]
    maj_metrics = compute_classification_metrics(sample_yt, np.full_like(sample_yt, maj_class))

    boot = patient_level_bootstrap(per_seed_records, n_resamples=n_resamples, seed=42)
    mean_across_seeds = {
        k: round(float(np.mean([per_seed_metrics[f"s{s}"][k] for s in seeds])), 6)
        for k in ("macro_f1", "balanced_accuracy", "suspect_recall", "accuracy_all_eyes", "aurc", "brier", "ece_10bin")
    }
    rejected_ids = sorted(
        {r["image_id"] for r in per_seed_records[f"s{seeds[0]}"] if int(r["y_pred"]) == -1}
    )

    return {
        "model_id": model_id,
        "seeds": seeds,
        "n_eyes_per_seed": expected_eyes,
        "rejected_no_pred_ids": rejected_ids,
        "majority_class_id": maj_class,
        "majority_class_macro_f1": maj_metrics["macro_f1"],
        "mean_across_seeds": mean_across_seeds,
        "per_seed_metrics": per_seed_metrics,
        "bootstrap_2000_patient_level": boot,
        "g2_beats_majority_class": mean_across_seeds["macro_f1"] > maj_metrics["macro_f1"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score outer-test folds and append to test_ledger.csv.")
    parser.add_argument("--outer-preds-dir", type=Path, required=True)
    parser.add_argument("--ledger-path", type=Path, default=Path("reports/test_ledger.csv"))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--git-commit", type=str, required=True)
    parser.add_argument("--config-hash", type=str, required=True)
    parser.add_argument("--split-hash", type=str, required=True)
    parser.add_argument("--reason", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--n-resamples", type=int, default=2000)
    args = parser.parse_args(argv)

    result = score_outer_predictions(
        outer_preds_dir=args.outer_preds_dir,
        model_id=args.model_id,
        seeds=args.seeds,
        n_resamples=args.n_resamples,
    )
    result["git_commit"] = args.git_commit
    result["config_hash"] = args.config_hash
    result["split_hash"] = args.split_hash
    result["reason"] = args.reason
    result["result_sha256"] = hashlib.sha256(
        json.dumps(result["mean_across_seeds"], sort_keys=True).encode("utf-8")
    ).hexdigest().upper()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    append_test_ledger(
        args.ledger_path,
        git_commit=args.git_commit,
        model_id=args.model_id,
        config_hash=args.config_hash,
        split_hash=args.split_hash,
        seeds=",".join(str(s) for s in args.seeds),
        n_eyes_per_seed=result["n_eyes_per_seed"],
        reason=args.reason,
        output_json=str(args.output_json),
    )
    print(json.dumps({k: v for k, v in result.items() if k != "per_seed_metrics"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
