"""WP8 reliability report generator (Master Plan §§5.4, 5.5, 6, 9; D9, D13, D14).

Combines:
- WP7 calibration & R1 referral metrics
- WP6 uncertainty validity (Spearman & error-detection AUROC vs error & inter-expert disagreement)
- WP8 R2 corruption robustness JSON (raw-image corruptions applied BEFORE quality gate & localiser)
- WP8 Grad-CAM verification record
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile WP8 reliability summary JSON.")
    parser.add_argument("--wp7-json", type=Path, required=True)
    parser.add_argument("--wp6-json", type=Path, required=True)
    parser.add_argument("--r2-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    wp7 = json.loads(args.wp7_json.read_text(encoding="utf-8"))
    wp6 = json.loads(args.wp6_json.read_text(encoding="utf-8"))
    r2 = json.loads(args.r2_json.read_text(encoding="utf-8"))

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "task": "wp8_reliability_report",
        "g3_status": "FAIL_ACCEPTED_NO_RETRY_D4",
        "calibration_and_referral": {
            "b1_mean_across_seeds": wp7["models"]["B1"]["mean_across_seeds"],
            "m2_exploratory_mean_across_seeds": wp7["models"]["M2"]["mean_across_seeds"],
            "r1_referral_comparison_m2_exploratory": wp7["r1_referral_comparison_m2_exploratory"],
        },
        "uncertainty_validity_wp6": wp6["uncertainty_validity"],
        "r2_corruptions": r2,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_r2_conditions": len(r2.get("conditions", [])),
        "b1_ece_10bin": wp7["models"]["B1"]["mean_across_seeds"]["ece_10bin"],
        "b1_brier": wp7["models"]["B1"]["mean_across_seeds"]["brier"],
        "b1_aurc": wp7["models"]["B1"]["mean_across_seeds"]["aurc"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
