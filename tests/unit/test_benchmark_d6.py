"""Unit tests for WP0 D6 benchmark preparation script (pure logic & CLI guards only).

Does NOT import torch/timm, does NOT require CUDA/GPU, and does NOT run any
synthetic GPU benchmark or fabricate timing numbers.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_d6.py"
SPEC = importlib.util.spec_from_file_location("glaucotrust_benchmark_d6", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bench
SPEC.loader.exec_module(bench)


def test_projection_formula_and_threshold() -> None:
    # 135 * (5 * 2.0 + 40 * 10.0) / 3600 = 135 * 410 / 3600 = 15.375 hours
    low = bench.compute_projection(2.0, 10.0)
    assert low["projected_gpu_hours"] == pytest.approx(15.375)
    assert low["decision"] == "KEEP_135_RUNS"

    # Exactly 60.0 hours -> KEEP_135_RUNS
    # Solve 135 * (5 * 0 + 40 * t_full) / 3600 = 60 -> 1.5 * t_full = 60 -> t_full = 40.0
    exact = bench.compute_projection(1.0, 39.875)
    assert exact["projected_gpu_hours"] == pytest.approx(60.0)
    assert exact["decision"] == "KEEP_135_RUNS"

    # Above 60.0 hours -> REDUCE_TO_90_RUNS
    high = bench.compute_projection(4.0, 45.0)
    assert high["projected_gpu_hours"] == pytest.approx(135 * (20.0 + 1800.0) / 3600.0)
    assert high["decision"] == "REDUCE_TO_90_RUNS"


def test_projection_rejects_invalid_timings() -> None:
    with pytest.raises(ValueError, match="t_head_s"):
        bench.compute_projection(0.0, 10.0)
    with pytest.raises(ValueError, match="t_full_s"):
        bench.compute_projection(2.0, -1.0)
    with pytest.raises(ValueError, match="t_head_s"):
        bench.compute_projection(float("nan"), 10.0)


def test_python_version_guard() -> None:
    assert bench.check_python_version((3, 12))[0] is True
    assert bench.check_python_version((3, 13))[0] is False
    assert bench.check_python_version((3, 14))[0] is False


def test_cli_help_and_guards(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--precision" in help_proc.stdout
    assert "--approve-amp" in help_proc.stdout

    # Refuses AMP without explicit --approve-amp (on Python 3.12)
    amp_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--precision",
            "amp_fp16",
            "--data-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert amp_proc.returncode == 2
    assert "REFUSED" in amp_proc.stderr

    # Refuses missing/empty real PAPILA directory
    data_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--precision",
            "fp32",
            "--data-dir",
            str(tmp_path / "missing_papila"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert data_proc.returncode == 2
    assert "REFUSED" in data_proc.stderr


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


def test_discover_papila_samples_three_row_xlsx_no_torch(tmp_path: Path) -> None:
    """End-to-end test of discover_papila_samples using a 3-row XLSX synthetic folder."""
    pap = tmp_path / "papila"
    fundus = pap / "FundusImages"
    clinical = pap / "ClinicalData"
    fundus.mkdir(parents=True)
    clinical.mkdir(parents=True)

    header_rows = [
        ["", "Age", "Gender", "Diagnosis", "Refractive_Defect", "", ""],
        ["", "Age", "Gender", "Diagnosis", "dioptre_1", "dioptre_2", "astigmatism"],
        ["ID"],
    ]
    patients = [
        ("#002", "0", "1"),
        ("#004", "0", "0"),
        ("#005", "1", "2"),
        ("#006", "2", "0"),
        ("#007", "0", "0"),
    ]
    od_rows = [*header_rows]
    os_rows = [*header_rows]
    for raw_id, od_lbl, os_lbl in patients:
        od_rows.append([raw_id, "55", "0", od_lbl, "0", "0", "0"])
        os_rows.append([raw_id, "55", "0", os_lbl, "0", "0", "0"])
        pid = f"RET{int(raw_id.lstrip('#')):03d}"
        # Empty placeholder bytes are sufficient because discover_papila_samples does not decode images.
        (fundus / f"{pid}OD.jpg").write_bytes(b"img")
        (fundus / f"{pid}OS.jpg").write_bytes(b"img")

    _write_minimal_xlsx(clinical / "patient_data_od.xlsx", od_rows)
    _write_minimal_xlsx(clinical / "patient_data_os.xlsx", os_rows)

    samples, meta = bench.discover_papila_samples(pap, train_fraction=0.8, seed=42)
    assert meta["total_patients_matched"] == 5
    assert meta["benchmark_patients"] == 4
    assert meta["benchmark_eyes"] == 8
    assert len(samples) == 8
    assert sum(meta["benchmark_class_counts"].values()) == 8
    # Patient-grouped check: every selected patient has both OD and OS eyes
    selected_pids = {p.stem[:6] for p, _ in samples}
    assert len(selected_pids) == 4
    for pid in selected_pids:
        stems = {p.stem for p, _ in samples if p.stem.startswith(pid)}
        assert stems == {f"{pid}OD", f"{pid}OS"}
