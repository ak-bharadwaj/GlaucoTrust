"""Unit tests for WP0 scripts/audit.py using temporary synthetic fixtures ONLY.

These synthetic fixtures exist solely inside pytest tmp_path and are NEVER
written to reports/ or presented as real dataset evidence.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "audit.py"
SPEC = importlib.util.spec_from_file_location("glaucotrust_audit", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


def _write_rgb(path: Path, size: tuple[int, int] = (16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((size[1], size[0], 3), dtype=np.uint8)).save(path)


def _build_synthetic_papila(
    raw_root: Path,
    patient_labels: list[tuple[str, str, str]],
    *,
    skip_images: set[str] | None = None,
    skip_contours: set[str] | None = None,
    corrupt_images: set[str] | None = None,
    include_clinical_noise: bool = True,
) -> Path:
    """Create a minimal synthetic PAPILA directory inside tmp_path."""
    pap = raw_root / "papila"
    (pap / "FundusImages").mkdir(parents=True, exist_ok=True)
    (pap / "ClinicalData").mkdir(parents=True, exist_ok=True)
    (pap / "ExpertsSegmentations").mkdir(parents=True, exist_ok=True)

    skip_images = skip_images or set()
    skip_contours = skip_contours or set()
    corrupt_images = corrupt_images or set()

    for eye_name, idx in (("OD", 1), ("OS", 2)):
        csv_path = pap / "ClinicalData" / f"patient_data_{eye_name.lower()}.csv"
        fieldnames = ["ID", "Diagnosis"]
        if include_clinical_noise:
            fieldnames.extend(["IOP", "VisualField_MD", "Pachymetry"])
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in patient_labels:
                pid = row[0]
                diag = row[idx]
                rec = {"ID": pid, "Diagnosis": diag}
                if include_clinical_noise:
                    rec.update({"IOP": "22", "VisualField_MD": "-3.1", "Pachymetry": "540"})
                writer.writerow(rec)

                stem = f"{pid}{eye_name}"
                img_path = pap / "FundusImages" / f"{stem}.jpg"
                if stem not in skip_images:
                    if stem in corrupt_images:
                        img_path.write_bytes(b"NOT_A_VALID_JPEG")
                    else:
                        _write_rgb(img_path)
                for exp in ("exp1", "exp2"):
                    for kind in ("disc", "cup"):
                        cname = f"{stem}_{kind}_{exp}.txt"
                        if cname not in skip_contours:
                            (pap / "ExpertsSegmentations" / cname).write_text("0 0\n1 1\n", encoding="utf-8")
    return pap


def _build_synthetic_refuge1(raw_root: Path) -> None:
    _write_rgb(raw_root / "refuge1" / "training" / "images" / "g0001.jpg")


def _status_map(result: dict) -> dict[str, dict]:
    return {c["name"]: c for c in result["checks"]}


def test_correct_label_mappings_and_raw_preserved(tmp_path: Path) -> None:
    assert audit.map_raw_label("0") == "healthy"
    assert audit.map_raw_label(1) == "glaucoma"
    assert audit.map_raw_label("2.0") == "suspect"
    with pytest.raises(ValueError, match="Invalid PAPILA raw label"):
        audit.map_raw_label("3")

    _build_synthetic_papila(tmp_path, [("RET001", "0", "1"), ("RET002", "2", "0")])
    _build_synthetic_refuge1(tmp_path)
    res = audit.run_audit(
        tmp_path,
        expected_patients=2,
        expected_eyes=4,
        expected_class_counts={"0": 2, "1": 1, "2": 1},
    )
    sm = _status_map(res)
    assert sm["papila_reconciliation"]["status"] == "PASS"
    assert sm["papila_reconciliation"]["evidence"]["clinical_measurements_emitted"] is False
    assert sm["papila_reconciliation"]["evidence"]["class_counts_raw"] == {"0": 2, "1": 1, "2": 1}


def test_no_phash_imported_in_wp0() -> None:
    src = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "imagehash" not in src


def test_missing_files_flagged(tmp_path: Path) -> None:
    _build_synthetic_papila(tmp_path, [("RET001", "0", "0")], skip_images={"RET001OS"})
    _build_synthetic_refuge1(tmp_path)
    res = audit.run_audit(
        tmp_path,
        expected_patients=1,
        expected_eyes=2,
        expected_class_counts={"0": 2, "1": 0, "2": 0},
    )
    sm = _status_map(res)
    assert sm["papila_reconciliation"]["status"] == "FAIL"
    assert "RET001OS" in sm["papila_reconciliation"]["evidence"]["missing_images_for_records"]


def test_duplicate_identifiers_detected(tmp_path: Path) -> None:
    _build_synthetic_papila(tmp_path, [("RET001", "0", "0"), ("RET001", "0", "0")])
    _build_synthetic_refuge1(tmp_path)
    res = audit.run_audit(
        tmp_path,
        expected_patients=1,
        expected_eyes=2,
        expected_class_counts={"0": 2, "1": 0, "2": 0},
    )
    sm = _status_map(res)
    assert sm["papila_reconciliation"]["status"] == "FAIL"
    dups = sm["papila_reconciliation"]["evidence"]["pairing"]["duplicate_patient_eye_pairs"]
    assert "RET001:OD" in dups and "RET001:OS" in dups

    # Also test manifest duplicate image_id detection
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(audit.MANIFEST_COLUMNS)
        base = ["IMG1", "papila", "v2", "RET001", "OD", "0", "healthy", "p", "abc", "", "", "", "", "", "cls", "0", "0", "0", ""]
        w.writerow(base)
        w.writerow(base)
    mres = audit.validate_manifest_file(manifest)
    assert mres.status == "FAIL"
    assert "IMG1" in mres.evidence["duplicate_image_ids"]


def test_od_os_pairing_missing_eye(tmp_path: Path) -> None:
    pap = tmp_path / "papila"
    (pap / "ClinicalData").mkdir(parents=True)
    with (pap / "ClinicalData" / "patient_data_od.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "Diagnosis"])
        w.writeheader()
        w.writerow({"ID": "RET001", "Diagnosis": "0"})
    _build_synthetic_refuge1(tmp_path)
    res = audit.run_audit(
        tmp_path,
        expected_patients=1,
        expected_eyes=2,
        expected_class_counts={"0": 2, "1": 0, "2": 0},
    )
    sm = _status_map(res)
    assert sm["papila_reconciliation"]["status"] == "FAIL"
    assert "RET001" in sm["papila_reconciliation"]["evidence"]["pairing"]["missing_os_patients"]


def test_incorrect_class_counts_fail(tmp_path: Path) -> None:
    _build_synthetic_papila(tmp_path, [("RET001", "0", "0"), ("RET002", "1", "1")])
    _build_synthetic_refuge1(tmp_path)
    res = audit.run_audit(
        tmp_path,
        expected_patients=2,
        expected_eyes=4,
        expected_class_counts={"0": 2, "1": 1, "2": 1},
    )
    sm = _status_map(res)
    assert sm["papila_reconciliation"]["status"] == "FAIL"
    assert sm["papila_reconciliation"]["evidence"]["class_counts_raw"] == {"0": 2, "1": 2}


def test_sha256_verification(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    payload = b"glaucotrust-wp0-sha256-test"
    sample.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest().upper()
    ok, actual = audit.verify_sha256(sample, expected)
    assert ok is True and actual == expected
    bad, _ = audit.verify_sha256(sample, "0" * 64)
    assert bad is False


def test_missing_annotations_flagged(tmp_path: Path) -> None:
    _build_synthetic_papila(
        tmp_path,
        [("RET001", "0", "2")],
        skip_contours={"RET001OS_cup_exp2.txt"},
    )
    _build_synthetic_refuge1(tmp_path)
    res = audit.run_audit(
        tmp_path,
        expected_patients=1,
        expected_eyes=2,
        expected_class_counts={"0": 1, "1": 0, "2": 1},
    )
    sm = _status_map(res)
    assert sm["papila_reconciliation"]["status"] == "FAIL"
    ev = sm["papila_reconciliation"]["evidence"]
    assert ev["missing_contour_count"] == 1
    assert "ret001os_cup_exp2.txt" in ev["missing_contour_samples"]


def test_corrupt_images_flagged(tmp_path: Path) -> None:
    _build_synthetic_papila(tmp_path, [("RET001", "0", "1")], corrupt_images={"RET001OD"})
    _build_synthetic_refuge1(tmp_path)
    res = audit.run_audit(
        tmp_path,
        expected_patients=1,
        expected_eyes=2,
        expected_class_counts={"0": 1, "1": 1, "2": 0},
    )
    sm = _status_map(res)
    assert sm["papila_images"]["status"] == "FAIL"
    assert len(sm["papila_images"]["evidence"]["corrupt"]) == 1


def test_invalid_dataset_paths_and_exclusions(tmp_path: Path) -> None:
    missing_root = tmp_path / "does_not_exist"
    res = audit.run_audit(missing_root)
    assert res["overall_status"] == "FAIL"
    assert _status_map(res)["raw_root_exists"]["status"] == "FAIL"

    # Excluded datasets G1020 / REFUGE2 trigger FAIL
    (tmp_path / "g1020").mkdir()
    res2 = audit.run_audit(tmp_path)
    assert _status_map(res2)["dataset_exclusions"]["status"] == "FAIL"
