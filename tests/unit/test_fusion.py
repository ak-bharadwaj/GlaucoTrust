"""WP7 unit tests: leakage guard, temperature scaling, C1 paired-eye shuffle, G4 rule."""

from __future__ import annotations

import numpy as np
import pytest

from glaucotrust.fusion.pipeline import (
    compute_r1_referral_comparison,
    fit_temperature_nll,
    run_fusion_fold,
    shuffle_patient_uncertainty,
    verify_no_patient_leakage,
)


def _synth_rows(prefix: str, n_pats: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pats):
        pid = f"{prefix}_P{p:03d}"
        cls = p % 3
        for eye in ("OD", "OS"):
            lg = rng.normal(0, 0.5, size=3)
            lg[cls] += 1.5
            rows.append(
                {
                    "image_id": f"{pid}{eye}",
                    "patient_id": pid,
                    "label_raw": cls,
                    "inner_fold": p % 4,
                    "logits": lg.tolist(),
                    "anatomy_available": not (p == 0 and eye == "OS"),
                    "vcdr_mean": 0.3 + 0.15 * cls + float(rng.normal(0, 0.03)),
                    "vcdr_std": 0.02 + 0.01 * cls,
                    "vcdr_q05": 0.25 + 0.15 * cls,
                    "vcdr_q95": 0.35 + 0.15 * cls,
                    "valid_rate": 1.0,
                }
            )
    return rows


def test_leakage_guard_raises_on_patient_overlap() -> None:
    tr = _synth_rows("TR", 4, 1)
    te = _synth_rows("TE", 4, 2)
    verify_no_patient_leakage(tr, te, ctx="unit")
    te[0]["patient_id"] = tr[0]["patient_id"]
    with pytest.raises(RuntimeError, match="LEAKAGE DETECTED"):
        verify_no_patient_leakage(tr, te, ctx="unit")


def test_temperature_scaling_bounded() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 5, size=(60, 3))
    y = logits.argmax(axis=1)
    t = fit_temperature_nll(logits, y)
    assert 0.05 <= t <= 10.0


def test_c1_shuffle_preserves_paired_eyes() -> None:
    rows = _synth_rows("TR", 10, 7)
    shuf = shuffle_patient_uncertainty(rows, rng=np.random.default_rng(42))
    assert shuf.shape == (len(rows), 4)
    # OD and OS of the same patient MUST receive identical shuffled uncertainty tuple
    for p in range(10):
        np.testing.assert_allclose(shuf[2 * p], shuf[2 * p + 1])


def test_run_fusion_fold_modes_and_fallback() -> None:
    tr = _synth_rows("TR", 24, 11)
    te = _synth_rows("TE", 12, 22)
    for mode in ("B0", "M1", "M2"):
        out = run_fusion_fold(inner_oof_rows=tr, outer_test_rows=te, mode=mode)
        assert len(out["predictions"]) == len(te)
        unavail = [p for p in out["predictions"] if not p["anatomy_available"]]
        assert len(unavail) == 1
        if mode == "B0":
            assert unavail[0]["y_pred"] == -1
            assert unavail[0]["path"] == "rejected_no_pred"
        else:
            assert unavail[0]["path"] == "visual_only_fallback"
            assert unavail[0]["y_pred"] in (0, 1, 2)

    r1 = compute_r1_referral_comparison({"s11": out["predictions"]})
    assert 0.0 <= r1["by_calibrated_max_prob"]["aurc_mean"] <= 1.0
    assert 0.0 <= r1["by_vcdr_std"]["aurc_mean"] <= 1.0
