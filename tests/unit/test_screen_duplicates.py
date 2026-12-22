"""Unit tests for pure threshold/calibration logic in scripts/screen_duplicates.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "screen_duplicates.py"
SPEC = importlib.util.spec_from_file_location("glaucotrust_screen_duplicates", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
sd = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sd
SPEC.loader.exec_module(sd)


def test_threshold_separates_clean_controls() -> None:
    pos = [40, 55, 80, 120]
    neg = [0, 2, 4, 6]
    res = sd.compute_threshold_from_controls(pos, neg)
    assert res["separated"] is True
    assert res["actual_gap"] == 34
    assert 6 < res["threshold_inliers"] < 40
    assert res["pos_above_threshold"] == 4
    assert res["neg_above_threshold"] == 0


def test_threshold_refuses_overlapping_or_narrow_controls() -> None:
    overlap = sd.compute_threshold_from_controls([5, 10, 20], [0, 6, 8])
    assert overlap["separated"] is False
    assert overlap["threshold_inliers"] is None

    narrow = sd.compute_threshold_from_controls([12, 30], [0, 5])
    assert narrow["separated"] is False
    assert narrow["actual_gap"] == 7
    assert narrow["threshold_inliers"] is None


def test_threshold_rejects_empty_controls() -> None:
    with pytest.raises(ValueError):
        sd.compute_threshold_from_controls([], [0, 1])
    with pytest.raises(ValueError):
        sd.compute_threshold_from_controls([20, 30], [])
