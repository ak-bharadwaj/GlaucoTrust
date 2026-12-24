"""Unit tests for post-hoc vCDR adaptation extension helpers (no GPU/torch needed for CPU tests)."""

from __future__ import annotations

import numpy as np

from scripts.run_extension_cpu import binary_auroc, generate_patient_draws


def test_patient_draws_deterministic_and_grouped() -> None:
    pats = [f"RET{i:03d}" for i in range(60)]
    d1 = generate_patient_draws(pats, k_values=(0, 5, 10), n_draws=20, seed=42)
    d2 = generate_patient_draws(pats, k_values=(0, 5, 10), n_draws=20, seed=42)
    assert d1 == d2
    assert d1["0"] == [[]]
    assert len(d1["5"]) == 20
    assert all(len(set(row)) == 5 for row in d1["5"])


def test_binary_auroc_exact_cases() -> None:
    y = np.array([0, 0, 1, 1])
    assert binary_auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert binary_auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert binary_auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
