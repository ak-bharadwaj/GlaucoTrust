"""Unit tests for WP2 scripts/make_splits.py using temporary synthetic fixtures ONLY."""

from __future__ import annotations

import importlib.util
import sys
import xml.sax.saxutils as sx
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "make_splits.py"
SPEC = importlib.util.spec_from_file_location("glaucotrust_make_splits", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
ms = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ms
SPEC.loader.exec_module(ms)


def _write_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    def _col(idx: int) -> str:
        name = ""
        n = idx + 1
        while n:
            n, rem = divmod(n - 1, 26)
            name = chr(ord("A") + rem) + name
        return name

    body = []
    for r_idx, row in enumerate(rows, start=1):
        cells = [
            f'<c r="{_col(c_idx)}{r_idx}" t="inlineStr"><is><t>{sx.escape(v)}</t></is></c>'
            for c_idx, v in enumerate(row)
        ]
        body.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(body)}</sheetData></worksheet>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", xml)


def _write_square_contour(path: Path, x0: int, y0: int, x1: int, y1: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{x0} {y0}\n{x1} {y0}\n{x1} {y1}\n{x0} {y1}\n", encoding="utf-8")


def _build_synthetic_papila(root: Path, n_patients: int = 15) -> Path:
    pap = root / "data" / "raw" / "papila"
    fdir = pap / "FundusImages"
    cdir = pap / "ClinicalData"
    sdir = pap / "ExpertsSegmentations" / "Contours"
    fdir.mkdir(parents=True)
    cdir.mkdir(parents=True)
    sdir.mkdir(parents=True)

    headers = [
        ["", "Age", "Gender", "Diagnosis"],
        ["", "Age", "Gender", "Diagnosis"],
        ["ID"],
    ]
    od_rows = [*headers]
    os_rows = [*headers]
    rng = np.random.default_rng(7)
    for i in range(n_patients):
        pid_num = i + 1
        raw_id = f"#{pid_num:03d}"
        pid = f"RET{pid_num:03d}"
        lbl = str(i % 3)  # balanced 0/1/2 across patients
        od_rows.append([raw_id, "50", "0", lbl])
        os_rows.append([raw_id, "50", "0", lbl])
        for eye in ("OD", "OS"):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(fdir / f"{pid}{eye}.jpg")
            for exp in ("exp1", "exp2"):
                _write_square_contour(sdir / f"{pid}{eye}_disc_{exp}.txt", 16, 16, 48, 48)
                _write_square_contour(sdir / f"{pid}{eye}_cup_{exp}.txt", 24, 24, 40, 40)
            # Add an ignored D16 " 2.txt" file with intentionally different coords to prove ignored
            if i == 0 and eye == "OD":
                _write_square_contour(sdir / f"{pid}{eye}_cup_exp2 2.txt", 1, 1, 5, 5)
    _write_minimal_xlsx(cdir / "patient_data_od.xlsx", od_rows)
    _write_minimal_xlsx(cdir / "patient_data_os.xlsx", os_rows)
    return pap


def test_rasterize_contour_bounds_and_area(tmp_path: Path) -> None:
    good = tmp_path / "good.txt"
    _write_square_contour(good, 10, 20, 30, 40)
    mask = ms.rasterize_contour_txt(good, 64, 64)
    assert mask.shape == (64, 64)
    assert int((mask > 0).sum()) > 0

    oob = tmp_path / "oob.txt"
    _write_square_contour(oob, 10, 20, 100, 40)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        ms.rasterize_contour_txt(oob, 64, 64)


def test_find_duplicate_candidates_hamming_threshold() -> None:
    entries = [
        {"image_id": "A_OD", "patient_id": "A", "phash": "0000000000000000"},
        {"image_id": "A_OS", "patient_id": "A", "phash": "000000000000000f"},  # dist 4 same patient
        {"image_id": "B_OD", "patient_id": "B", "phash": "000000000000003f"},  # dist 6 cross patient
        {"image_id": "C_OD", "patient_id": "C", "phash": "ffffffffffffffff"},  # dist 64
    ]
    dups = ms.find_duplicate_candidates(entries, max_hamming=6)
    pairs = {(d["image_id_a"], d["image_id_b"], d["same_patient"], d["hamming_distance"]) for d in dups}
    assert ("A_OD", "A_OS", True, 4) in pairs
    assert ("A_OD", "B_OD", False, 6) in pairs
    assert ("A_OS", "B_OD", False, 2) in pairs
    assert all("C_OD" not in (d["image_id_a"], d["image_id_b"]) for d in dups)


def test_build_and_verify_manifest_masks_d16_and_disjoint_folds(tmp_path: Path) -> None:
    pap = _build_synthetic_papila(tmp_path, n_patients=15)
    manifest_out = tmp_path / "data" / "manifests" / "papila_manifest.csv"
    masks_dir = tmp_path / "data" / "masks" / "papila"
    splits_out = tmp_path / "data" / "splits" / "splits_papila.json"
    dups_out = tmp_path / "data" / "manifests" / "duplicate_candidates.json"
    mask_audit_out = tmp_path / "data" / "manifests" / "mask_audit.json"

    summary = ms.build_papila_artifacts(
        papila_dir=pap,
        repo_root=tmp_path,
        manifest_out=manifest_out,
        masks_dir=masks_dir,
        splits_out=splits_out,
        dups_out=dups_out,
        mask_audit_out=mask_audit_out,
    )
    assert summary["patients"] == 15
    assert summary["eyes"] == 30
    assert summary["mask_audit_summary"]["ignored_d16_count"] == 1
    assert summary["mask_audit_summary"]["rasterized_mask_count"] == 120

    # Verify original contour used (not " 2.txt" box [1,1,5,5])
    cup_mask = np.asarray(Image.open(masks_dir / "RET001OD_cup_exp2.png"))
    assert cup_mask[32, 32] == 255
    assert cup_mask[3, 3] == 0

    ver = ms.verify_artifacts(
        repo_root=tmp_path,
        manifest_path=manifest_out,
        splits_path=splits_out,
        expected_patients=15,
        expected_eyes=30,
        expected_class_counts={"0": 10, "1": 10, "2": 10},
    )
    assert ver["status"] == "PASS"
    assert ver["error_count"] == 0
    assert ver["fold_hash"] == summary["fold_hash"]
    assert ver["sklearn_version"] == summary["sklearn_version"]


@pytest.mark.parametrize("bad_version", ["1.6.1", "1.7.9", "1.8.0rc1", "0.24.2", "invalid"])
def test_check_sklearn_version_refuses_below_1_8_0(bad_version: str) -> None:
    with pytest.raises(RuntimeError):
        ms.check_sklearn_version(bad_version)


@pytest.mark.parametrize("good_version", ["1.8.0", "1.8.1", "1.9.1", "1.10.0"])
def test_check_sklearn_version_accepts_1_8_0_or_later(good_version: str) -> None:
    assert ms.check_sklearn_version(good_version) == good_version


def test_build_folds_and_cli_refuse_sklearn_1_6_1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(ms.sklearn, "__version__", "1.6.1")
    with pytest.raises(RuntimeError, match="PR #32540"):
        ms.build_folds([])

    exit_code = ms.main(["--repo-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "PR #32540" in captured.err
