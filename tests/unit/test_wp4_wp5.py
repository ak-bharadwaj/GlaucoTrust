"""Unit tests for WP4 (D9 metrics, append-only ledger, classifier weights) and WP5 (vCDR/D11 §C)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from glaucotrust.evaluation.metrics import (
    compute_classification_metrics,
    compute_ece_equal_width,
    compute_tie_averaged_aurc,
)
from glaucotrust.models.classifier import compute_balanced_class_weights


def _load_script(name: str, filename: str):
    path = Path(__file__).resolve().parents[2] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


eval_seg = _load_script("glaucotrust_test_eval_seg", "eval_seg.py")
train_seg = _load_script("glaucotrust_test_train_seg", "train_segmenter.py")
eval_outer = _load_script("glaucotrust_test_eval_outer", "evaluate_outer.py")
run_cv = _load_script("glaucotrust_test_run_cv", "run_cv.py")


def test_d9_rejection_accounting_and_tie_averaged_aurc() -> None:
    # 4 eyes: true=[0, 1, 2, 2]; last suspect eye is rejected_no_pred (-1)
    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 1, 2, -1])
    probs = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [np.nan, np.nan, np.nan],
        ]
    )
    m = compute_classification_metrics(y_true, y_pred, probs)
    assert m["n_total"] == 4
    assert m["n_predicted"] == 3
    assert m["n_rejected_no_pred"] == 1
    assert m["n_excluded_no_probs"] == 1
    # Rejected suspect eye counts as FN -> suspect recall = 1/2 = 0.5 (never defaulted to healthy!)
    assert m["suspect_recall"] == 0.5
    assert m["confusion_matrix"]["cols_pred"][-1] == "rejected_no_pred"
    assert m["confusion_matrix"]["matrix"][2][3] == 1
    assert m["confusion_matrix"]["matrix"][2][0] == 0

    # Tie-averaging test: two tied confidences at 0.5 with errors [0, 1] -> expected 0.5 each
    rc = compute_tie_averaged_aurc(np.array([0.9, 0.5, 0.5, 0.0]), np.array([0.0, 0.0, 1.0, 1.0]))
    assert rc["tie_groups"] == 1
    assert rc["tied_samples"] == 2
    assert rc["aurc"] == pytest.approx((0.0 + 0.25 + 1.0 / 3.0 + 0.5) / 4.0, abs=1e-6)

    # Equal-width ECE
    ece = compute_ece_equal_width(np.array([0.9, 0.9]), np.array([1.0, 0.0]), n_bins=10)
    assert ece == pytest.approx(0.4, abs=1e-6)


def test_balanced_class_weights_d10_formula() -> None:
    w = compute_balanced_class_weights([0, 0, 0, 1, 2, 2], num_classes=3)
    assert w == pytest.approx([6 / 9, 6 / 3, 6 / 6])


def test_vcdr_synthetic_circles_and_d11_validity() -> None:
    h, w = 200, 200
    yy, xx = np.ogrid[:h, :w]
    disc = ((xx - 100) ** 2 + (yy - 100) ** 2 <= 40**2).astype(np.uint8)
    cup = ((xx - 100) ** 2 + (yy - 100) ** 2 <= 20**2).astype(np.uint8)
    res = eval_seg.compute_vcdr_from_masks(disc, cup, crop_box_xyxy=(0, 0, 200, 200))
    assert res["valid"] is True
    # Inclusive extent: disc=81 px, cup=41 px -> 41/81
    assert res["vcdr"] == pytest.approx(41.0 / 81.0, abs=1e-5)

    # Cup outside disc > 0.05 -> invalid, vCDR None
    cup_out = ((xx - 140) ** 2 + (yy - 100) ** 2 <= 20**2).astype(np.uint8)
    res_out = eval_seg.compute_vcdr_from_masks(disc, cup_out, crop_box_xyxy=(0, 0, 200, 200))
    assert res_out["valid"] is False
    assert res_out["vcdr"] is None
    assert res_out["reason"] == "cup_outside_disc_gt_0_05"

    # Empty cup -> invalid, cup_empty True
    res_emp = eval_seg.compute_vcdr_from_masks(disc, np.zeros_like(disc))
    assert res_emp["valid"] is False
    assert res_emp["cup_empty"] is True


def test_train_segmenter_blocks_papila_paths() -> None:
    with pytest.raises(RuntimeError, match="PAPILA"):
        train_seg._assert_no_papila([{"image_path": "papila/FundusImages/RET001OD.jpg"}])


def test_evaluate_outer_ledger_is_append_only(tmp_path: Path) -> None:
    ledger = tmp_path / "test_ledger.csv"
    eval_outer.append_test_ledger(
        ledger,
        git_commit="aaa",
        model_id="B1",
        config_hash="cfg1",
        split_hash="spl1",
        seeds="11,22,33",
        n_eyes_per_seed=488,
        reason="first run",
        output_json="out1.json",
    )
    eval_outer.append_test_ledger(
        ledger,
        git_commit="bbb",
        model_id="M2",
        config_hash="cfg2",
        split_hash="spl1",
        seeds="11,22,33",
        n_eyes_per_seed=488,
        reason="second run",
        output_json="out2.json",
    )
    with ledger.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["model_id"] == "B1"
    assert rows[1]["model_id"] == "M2"


def test_run_cv_rejects_tampered_fold_hash(tmp_path: Path) -> None:
    bad = tmp_path / "splits.json"
    bad.write_text(
        json.dumps({"fold_hash": "BAD", "outer_folds": {}, "inner_folds": {}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="fold_hash mismatch"):
        run_cv.verify_splits_integrity(bad)
