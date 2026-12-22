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
    assert res2["overall_status"] == "FAIL"
    assert _status_map(res2)["dataset_exclusions"]["status"] == "FAIL"


def test_column_and_filename_helpers_avoid_substring_false_positives() -> None:
    # _pick_column must not match "id" inside "Side" / "Width" / "Invalid"
    assert audit._pick_column(["Side", "Width", "Invalid"], ("id", "patient_id")) is None
    assert audit._pick_column(["Patient ID", "Side"], ("id", "patient_id")) == "Patient ID"
    assert audit._pick_column(["Diagnosis_Note", "Diagnosis"], ("diagnosis",)) == "Diagnosis"
    assert audit._pick_column(["Path", "Pattern"], ("pat",)) is None

    # _normalize_patient_id handles Excel float-formatted numeric IDs
    assert audit._normalize_patient_id("1.0") == "RET001"
    assert audit._normalize_patient_id("42.0") == "RET042"
    assert audit._normalize_patient_id("#7") == "RET007"
    assert audit._normalize_patient_id("RET003") == "RET003"

    # _infer_eye_from_filename must not match "od"/"os" inside ordinary words
    assert audit._infer_eye_from_filename("model_data.csv") is None
    assert audit._infer_eye_from_filename("loss_report.csv") is None
    assert audit._infer_eye_from_filename("od_os_combined.csv") is None
    assert audit._infer_eye_from_filename("patient_data_od.csv") == "OD"
    assert audit._infer_eye_from_filename("patient_data_os.xlsx") == "OS"


def test_parse_clinical_records_flags_missing_patient_id(tmp_path: Path) -> None:
    csv_path = tmp_path / "patient_data_od.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "Diagnosis"])
        w.writeheader()
        w.writerow({"ID": "", "Diagnosis": "0"})
    _, errors = audit.parse_clinical_records([csv_path])
    assert any("Missing patient ID" in e for e in errors)


def test_manifest_detects_missing_id_empty_label_mapped_and_dup_columns(tmp_path: Path) -> None:
    # Missing image_id + empty label_mapped when label_raw present + orphan label_mapped
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(audit.MANIFEST_COLUMNS)
        w.writerow(["", "papila", "v2", "RET001", "OD", "0", "", "p1", "abc", "", "", "", "", "", "cls", "0", "0", "0", ""])
        w.writerow(["IMG2", "refuge1", "v1", "", "", "", "healthy", "p2", "def", "", "", "", "", "", "seg", "", "", "", ""])
    res = audit.validate_manifest_file(manifest)
    assert res.status == "FAIL"
    assert res.evidence["missing_image_id_rows"] == [2]
    assert any("missing label_mapped" in e for e in res.evidence["label_errors"])
    assert any("without label_raw" in e for e in res.evidence["label_errors"])

    # Duplicate header detection
    dup_manifest = tmp_path / "dup_manifest.csv"
    headers = list(audit.MANIFEST_COLUMNS)
    headers[-1] = "image_id"
    with dup_manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerow(["IMG1"] + [""] * (len(headers) - 1))
    res_dup = audit.validate_manifest_file(dup_manifest)
    assert res_dup.status == "FAIL"
    assert "image_id" in res_dup.evidence["duplicate_columns"]


def test_papila_archive_only_and_fundus_scoping(tmp_path: Path) -> None:
    # Unextracted archive should report NOT RUN, not FAIL, for images/reconciliation
    pap_zip_only = tmp_path / "zip_only"
    (pap_zip_only / "papila").mkdir(parents=True)
    (pap_zip_only / "papila" / "PAPILA.zip").write_bytes(b"not-real-zip")
    checks, _ = audit.audit_papila(pap_zip_only / "papila")
    cm = {c.name: c for c in checks}
    assert cm["papila_version_checksum"].status == "FAIL"
    assert cm["papila_images"].status == "NOT RUN"
    assert cm["papila_reconciliation"].status == "NOT RUN"

    # Images inside HelpCode/ must not cause false orphan/contour FAILs
    extracted = tmp_path / "extracted"
    pap = _build_synthetic_papila(extracted, [("RET001", "0", "1")])
    _write_rgb(pap / "HelpCode" / "example_plot.png")
    (pap / "ClinicalData" / "~$patient_data_od.xlsx").write_bytes(b"lock")
    _build_synthetic_refuge1(extracted)
    res = audit.run_audit(
        extracted,
        expected_patients=1,
        expected_eyes=2,
        expected_class_counts={"0": 1, "1": 1, "2": 0},
    )
    sm = _status_map(res)
    assert sm["papila_images"]["status"] == "PASS"
    assert sm["papila_images"]["evidence"]["extra_images_outside_fundus_dir_count"] == 1
    assert sm["papila_reconciliation"]["status"] == "PASS"

    # Orphan image INSIDE FundusImages/ must FAIL reconciliation
    _write_rgb(pap / "FundusImages" / "RET999OD.jpg")
    res_orphan = audit.run_audit(
        extracted,
        expected_patients=1,
        expected_eyes=2,
        expected_class_counts={"0": 1, "1": 1, "2": 0},
    )
    sm_orphan = _status_map(res_orphan)
    assert sm_orphan["papila_reconciliation"]["status"] == "FAIL"
    assert "RET999OD" in sm_orphan["papila_reconciliation"]["evidence"]["orphan_images_without_record"]


def test_refuge1_archive_only_and_subset_counts_and_nested_exclusions(tmp_path: Path) -> None:
    # Archive-only REFUGE1 reports NOT RUN
    ref_zip = tmp_path / "ref_zip" / "refuge1"
    ref_zip.mkdir(parents=True)
    (ref_zip / "REFUGE.zip").write_bytes(b"placeholder")
    rchecks, _ = audit.audit_refuge1(ref_zip)
    assert rchecks[0].status == "NOT RUN"

    # Incomplete extracted REFUGE1 passes presence (training > 0) but fails 400/400/400 subset count check
    ref_inc = tmp_path / "ref_inc" / "refuge1"
    _write_rgb(ref_inc / "training" / "images" / "g0001.jpg")
    rchecks_inc, _ = audit.audit_refuge1(ref_inc)
    rcm = {c.name: c for c in rchecks_inc}
    assert rcm["refuge1_presence"].status == "PASS"
    assert rcm["refuge1_subset_counts"].status == "FAIL"

    # Exact custom subset count passes when training masks match too
    ref_ok = tmp_path / "ref_ok" / "refuge1"
    _write_rgb(ref_ok / "training" / "images" / "g0001.jpg")
    _write_rgb(ref_ok / "training" / "masks" / "g0001.bmp")
    _write_rgb(ref_ok / "offline_test" / "images" / "T0001.jpg")
    _write_rgb(ref_ok / "online_test" / "images" / "V0001.jpg")
    rchecks_ok, _ = audit.audit_refuge1(ref_ok, expected_per_subset=1)
    assert {c.name: c for c in rchecks_ok}["refuge1_subset_counts"].status == "PASS"

    # Nested excluded dataset detected; benign note file mentioning refuge2 is ignored
    excl_root = tmp_path / "excl"
    (excl_root / "notes").mkdir(parents=True)
    (excl_root / "notes" / "refuge1_vs_refuge2_note.txt").write_text("excluded", encoding="utf-8")
    assert audit.audit_exclusions(excl_root).status == "PASS"
    (excl_root / "sub" / "g1020").mkdir(parents=True)
    assert audit.audit_exclusions(excl_root).status == "FAIL"
    (excl_root / "sub" / "refuge2.zip").write_bytes(b"zip")
    excl_res = audit.audit_exclusions(excl_root)
    assert excl_res.status == "FAIL"
    assert "g1020" in excl_res.evidence["unexpected_present"]
    assert "refuge2" in excl_res.evidence["unexpected_present"]


def _write_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    """Create a minimal OOXML .xlsx file inside tmp_path using stdlib zipfile only."""
    import xml.sax.saxutils as sx
    import zipfile

    def _col_name(idx: int) -> str:
        name = ""
        n = idx + 1
        while n:
            n, rem = divmod(n - 1, 26)
            name = chr(ord("A") + rem) + name
        return name

    row_xml: list[str] = []
    for r_idx, r in enumerate(rows, start=1):
        cells_xml: list[str] = []
        for c_idx, val in enumerate(r):
            ref = f"{_col_name(c_idx)}{r_idx}"
            esc = sx.escape(val)
            cells_xml.append(f'<c r="{ref}" t="inlineStr"><is><t>{esc}</t></is></c>')
        row_xml.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml)}</sheetData>'
        "</worksheet>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_papila_three_row_xlsx_header_and_missing_required_columns(tmp_path: Path) -> None:
    # Valid 3-row multi-level header matching real PAPILA XLSX layout
    header_rows = [
        ["", "Age", "Gender", "Diagnosis", "Refractive_Defect", "", ""],
        ["", "Age", "Gender", "Diagnosis", "dioptre_1", "dioptre_2", "astigmatism"],
        ["ID"],
    ]
    valid_od = tmp_path / "patient_data_od.xlsx"
    valid_os = tmp_path / "patient_data_os.xlsx"
    _write_minimal_xlsx(
        valid_od,
        [*header_rows, ["#002", "55", "0", "2", "0", "0", "0"], ["#004", "62", "1", "0", "0", "0", "0"]],
    )
    _write_minimal_xlsx(
        valid_os,
        [*header_rows, ["#002", "55", "0", "1", "0", "0", "0"], ["#004", "62", "1", "0", "0", "0", "0"]],
    )
    records, errors = audit.parse_clinical_records([valid_od, valid_os])
    assert errors == []
    assert len(records) == 4
    assert {r["patient_id"] for r in records} == {"RET002", "RET004"}
    assert {r["eye"] for r in records} == {"OD", "OS"}
    assert [r["label_raw"] for r in records] == ["2", "0", "1", "0"]

    # Missing ID row (row 3 empty) MUST still fail
    no_id = tmp_path / "no_id_od.xlsx"
    _write_minimal_xlsx(no_id, [header_rows[0], header_rows[1], ["#002", "55", "0", "2", "0", "0", "0"]])
    recs_noid, errs_noid = audit.parse_clinical_records([no_id])
    assert recs_noid == []
    assert any("missing required ID/diagnosis columns" in e for e in errs_noid)

    # Missing Diagnosis column MUST still fail
    no_diag = tmp_path / "no_diag_od.xlsx"
    _write_minimal_xlsx(
        no_diag,
        [
            ["", "Age", "Gender", "IOP"],
            ["", "Age", "Gender", "Pneumatic"],
            ["ID"],
            ["#002", "55", "0", "18"],
        ],
    )
    recs_nodiag, errs_nodiag = audit.parse_clinical_records([no_diag])
    assert recs_nodiag == []
    assert any("missing required ID/diagnosis columns" in e for e in errs_nodiag)
