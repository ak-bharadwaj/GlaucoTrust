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
