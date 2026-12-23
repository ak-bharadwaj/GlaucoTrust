"""Build approved D20 Chákṣu v2 manifest rows and Option A 85/15 split.

Authoritative references:
- docs/GlaucoTrust Master Plan.md §§2 Rule 4, 4, 5.1, 9 (WP2/WP3)
- docs/DECISIONS.md D11 §A, D14, D20 (approved 2026-12-23)

Option A split:
- Pool official Train (1,009) + Test (336) = 1,345 images.
- 85% train / 15% val, stratified by camera (Bosch, Forus, Remidio), seed=42.
- Known Bosch P<n>_Image<1|2> patient pairs grouped into the same split.
- Explicitly discloses missing patient IDs for Forus, Remidio, and non-P* Bosch images.
- Zero PAPILA paths allowed (hard assertion).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from glaucotrust.contracts.schemas import ManifestRow

MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "dataset_id",
    "dataset_version",
    "patient_id",
    "eye",
    "label_raw",
    "label_mapped",
    "image_path",
    "sha256",
    "phash",
    "disc_mask_exp1",
    "cup_mask_exp1",
    "disc_mask_exp2",
    "cup_mask_exp2",
    "role",
    "outer_fold_s11",
    "outer_fold_s22",
    "outer_fold_s33",
    "exclude_reason",
)

SPLIT_SEED = 42
VAL_FRACTION = 0.15
EXPECTED_TOTAL = 1345
EXPECTED_BY_CAMERA = {"Bosch": 145, "Forus": 126, "Remidio": 1074}


def split_chaksu_option_a(
    rows: list[dict[str, Any]],
    *,
    val_fraction: float = VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign each row to 'ext_seg_train' or 'ext_seg_val' with camera stratification & Bosch grouping.

    Returns (role_by_image_id, summary_dict).
    """
    rng = random.Random(seed)
    by_cam_groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in sorted(rows, key=lambda x: x["image_id"]):
        if "papila" in r["image_path"].lower() or "papila" in r["disc_mask_path"].lower():
            raise RuntimeError(f"PAPILA leakage detected in Chákṣu rows: {r['image_id']}")
        by_cam_groups[r["camera"]][r["patient_id"]].append(r)

    role_by_id: dict[str, str] = {}
    cam_summary: dict[str, dict[str, int]] = {}
    for cam in sorted(by_cam_groups.keys()):
        groups = by_cam_groups[cam]
        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        total_cam = sum(len(groups[gk]) for gk in group_keys)
        target_val = max(1, int(round(total_cam * val_fraction)))

        # Greedy whole-group assignment to val without breaking known patient pairs
        val_count = 0
        for gk in group_keys:
            gsize = len(groups[gk])
            if val_count + gsize <= target_val:
                role = "ext_seg_val"
                val_count += gsize
            else:
                role = "ext_seg_train"
            for item in groups[gk]:
                role_by_id[item["image_id"]] = role

        cam_val = sum(1 for gk in group_keys for item in groups[gk] if role_by_id[item["image_id"]] == "ext_seg_val")
        cam_train = total_cam - cam_val
        cam_summary[cam] = {
            "total": total_cam,
            "train": cam_train,
            "val": cam_val,
            "unique_groups": len(group_keys),
            "grouped_multi_image_patients": sum(1 for gk in group_keys if len(groups[gk]) > 1),
        }

    # Verify zero known-patient group split across train and val
    group_roles: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        group_roles[r["patient_id"]].add(role_by_id[r["image_id"]])
    overlaps = sorted(gid for gid, rset in group_roles.items() if len(rset) > 1)
    if overlaps:
        raise RuntimeError(f"Patient group leaked across train/val: {overlaps}")

    payload = json.dumps(dict(sorted(role_by_id.items())), sort_keys=True, separators=(",", ":")).encode("utf-8")
    split_hash = hashlib.sha256(payload).hexdigest().upper()

    known_grouped = sum(1 for r in rows if r.get("patient_id_known"))
    unknown_pid = len(rows) - known_grouped
    summary = {
        "scheme": "Option A: pooled 85/15 stratified by camera, known Bosch P<n> pairs grouped",
        "seed": seed,
        "val_fraction_target": val_fraction,
        "split_hash": split_hash,
        "total_images": len(rows),
        "train_images": sum(1 for v in role_by_id.values() if v == "ext_seg_train"),
        "val_images": sum(1 for v in role_by_id.values() if v == "ext_seg_val"),
        "by_camera": cam_summary,
        "known_patient_id_rows": known_grouped,
        "missing_patient_id_rows_image_level": unknown_pid,
        "patient_overlap_count": len(overlaps),
        "papila_paths_present": 0,
    }
    return role_by_id, summary


def build_manifest(
    *,
    chaksu_rows_json: Path,
    manifest_out: Path,
    split_json_out: Path,
    expected_total: int | None = EXPECTED_TOTAL,
    expected_by_camera: dict[str, int] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = json.loads(chaksu_rows_json.read_text(encoding="utf-8"))
    if expected_total is not None and len(rows) != expected_total:
        raise RuntimeError(f"Expected {expected_total} Chákṣu rows, got {len(rows)}")
    target_cam = expected_by_camera if expected_by_camera is not None else (EXPECTED_BY_CAMERA if expected_total == EXPECTED_TOTAL else None)
    if target_cam is not None:
        cam_counts = dict(sorted(Counter(r["camera"] for r in rows).items()))
        if cam_counts != target_cam:
            raise RuntimeError(f"Camera counts mismatch: got {cam_counts}, expected {target_cam}")

    role_by_id, summary = split_chaksu_option_a(rows)

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for r in sorted(rows, key=lambda x: x["image_id"]):
            m_row = {
                "image_id": r["image_id"],
                "dataset_id": "chaksu",
                "dataset_version": "chaksu-v2",
                "patient_id": r["patient_id"],
                "eye": "",
                "label_raw": "",
                "label_mapped": "",
                "image_path": f"chaksu/{r['image_path']}",
                "sha256": r["sha256"],
                "phash": "",
                # STAPLE consensus mask stored in exp1 slots (external training target per D20)
                "disc_mask_exp1": f"chaksu/{r['disc_mask_path']}",
                "cup_mask_exp1": f"chaksu/{r['cup_mask_path']}",
                "disc_mask_exp2": "",
                "cup_mask_exp2": "",
                "role": role_by_id[r["image_id"]],
                "outer_fold_s11": "",
                "outer_fold_s22": "",
                "outer_fold_s33": "",
                "exclude_reason": "",
            }
            # Validate every row against amended D14 ManifestRow
            validated = ManifestRow.model_validate(
                {**m_row, "outer_fold_s11": None, "outer_fold_s22": None, "outer_fold_s33": None}
            )
            assert validated.dataset_id == "chaksu"
            writer.writerow(m_row)

    split_json_out.parent.mkdir(parents=True, exist_ok=True)
    split_payload = {
        "summary": summary,
        "roles": dict(sorted(role_by_id.items())),
        "rows_meta": {
            r["image_id"]: {
                "camera": r["camera"],
                "split_orig": r["split_orig"],
                "patient_id": r["patient_id"],
                "patient_id_known": bool(r.get("patient_id_known")),
                "image_path": r["image_path"],
                "disc_mask_path": r["disc_mask_path"],
                "cup_mask_path": r["cup_mask_path"],
            }
            for r in sorted(rows, key=lambda x: x["image_id"])
        },
    }
    split_json_out.write_text(json.dumps(split_payload, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Chákṣu v2 manifest & Option A 85/15 split.")
    parser.add_argument("--chaksu-rows", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--split-out", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = build_manifest(
        chaksu_rows_json=args.chaksu_rows,
        manifest_out=args.manifest_out,
        split_json_out=args.split_out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
