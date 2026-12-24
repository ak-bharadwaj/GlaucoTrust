# WP4 Report — Visual Baseline `B1` Nested CV (`135/135` Runs, `G2: PASS / APPROVED`)

**Date:** `2026-12-24`  
**Status:** **`G2: PASS — APPROVED`** (per `D23` / `D24`)  
**WP / commit:** WP4 / training executed at pinned commit `4ef1cf5382a9f467ca8b15f28d143cfaff038a20` (CI `51553248860`: `success`)  
**Hardware:** Kaggle private `NvidiaTeslaT4`, Python `3.12.15`, `torch 2.11.0+cu130`, `CUDA 13.0`, FP32 (`D10`, no AMP)

---

## 1. Files Changed / Evidence Added

- `reports/WP4.md` (this report)
- `reports/wp4/b1_outer_eval.json` (single authorized `evaluate_outer.py` output)
- `reports/wp4/rerun_check_s11_o0.json` (`D10` numerical reproducibility delta)
- `reports/test_ledger.csv` (append-only outer-test ledger, row 1)
- `docs/DECISIONS.md` (`D24` recorded)

*(No datasets, patient images, or `.safetensors` weights committed to Git. All `15/15` refit checkpoints are stored privately in Kaggle kernel outputs.)*

---

## 2. Run IDs, Hashes & GPU Sessions

| Session | Kaggle Kernel | Runs | Train Time | `fold_hash` Verified | Private Refits |
|---|---|---:|---:|:---:|:---:|
| Seed `11` | `bharadwajakshith/glaucotrust-wp4-b1-s11` v1 | `45/45` + rerun | `1.5377 h` | `237D0882...5FE95` | `5/5` (`isPrivate=True`) |
| Seed `22` | `bharadwajakshith/glaucotrust-wp4-b1-s22` v1 | `45/45` | `1.6456 h` | `237D0882...5FE95` | `5/5` (`isPrivate=True`) |
| Seed `33` | `bharadwajakshith/glaucotrust-wp4-b1-s33` v1 | `45/45` | `1.5962 h` | `237D0882...5FE95` | `5/5` (`isPrivate=True`) |

- **`configs/b1.yaml` SHA-256:** `5A9FEAED6210A230FAB0F1B45BF8B6090076B4A2CE729E66B45A096A69A4FAE5`
- **`fold_hash` (WP2, `sklearn 1.9.1`):** `237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95`
- **`localizer_d21.safetensors` SHA-256:** `36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801`
- **`b1_outer_eval.json` `result_sha256`:** `AFD9BE6EF04CF8EF7DF006CCD6ED3ED3731B2B2F9207E8F6B710409A2743C133`
- **Inner-selected hyperparameters (15 folds):** `lr = 1e-4` in `13/15` folds, `3e-5` in `2/15` folds; median best inner epochs per fold `[14, 20, 10, 17, 8, 19, 12, 16, 12, 13, 12, 10, 8, 15, 14]`, **overall median = `13`**.
- **Weekly GPU quota after WP4:** `timeUsed = 36,347.00s` (`10.10 h / 30.00 h/wk`, refresh `2026-12-26T00:00:00.000Z`).

---

## 3. `G2` Pass Criteria & Outer-Test Results (`n = 488` eyes per seed; `3` `rejected_no_pred`)

| Criterion | Threshold | Actual | Status | Evidence File |
|---|---|---|---|---|
| `B1` macro-F1 beats majority class | `> 0.270402` | **`0.502236`** (`95%` CI `[0.457421, 0.540779]`) | **`PASS`** | `reports/wp4/b1_outer_eval.json` |
| All 135 runs completed (no cuts) | `135` | **`135`** | **`PASS`** | `s11`/`s22`/`s33` logs |
| `D10` reproducibility rerun delta | reported | `max_abs = 0.001336`, `mean_abs = 0.000522` | **`PASS`** | `reports/wp4/rerun_check_s11_o0.json` |
| Single outer-test evaluation logged | `1` ledger row | Logged (`reports/test_ledger.csv`) | **`PASS`** | `reports/test_ledger.csv` |
| **Overall `G2` Gate** | Above | Pre-approved on pass (`D23`/`D24`) | **`PASS / APPROVED`** | `docs/DECISIONS.md` |

### Mean Across Seeds (`11, 22, 33`) & 2,000 Patient-Level Bootstrap

| Metric | Mean across seeds | 95% Patient-Level Bootstrap CI |
|---|---:|---:|
| **Macro-F1** (primary) | **`0.502236`** | `[0.457421, 0.540779]` |
| Balanced accuracy | `0.494237` | `[0.450987, 0.536464]` |
| Suspect recall (`n = 68`) | `0.210784` | `[0.139640, 0.286328]` |
| Accuracy (all `488` eyes) | `0.669399` | — |
| AURC (uncalibrated softmax, tie-avg) | `0.214628` | `[0.164914, 0.272192]` |
| Brier (uncalibrated, `n_excl = 3`) | `0.532302` | — |
| ECE 10-bin (uncalibrated, `n_excl = 3`) | `0.206793` | — |

### Per-Seed Breakdown

| Seed | Macro-F1 | Balanced Acc | Suspect Recall | Acc (all) | Acc (pred-only diag.) | AURC | Brier | ECE-10 | OvR AUC (macro) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s11` | `0.516331` | `0.508793` | `0.235294` | `0.676230` | `0.680412` | `0.209749` | `0.519462` | `0.191853` | `0.718059` |
| `s22` | `0.478799` | `0.476448` | `0.161765` | `0.655738` | `0.659794` | `0.216536` | `0.540810` | `0.209368` | `0.696760` |
| `s33` | `0.511577` | `0.497471` | `0.235294` | `0.676230` | `0.680412` | `0.217599` | `0.536634` | `0.219157` | `0.698182` |

- **Unified `D9` rejected eyes (`3` per seed, 1 healthy, 1 glaucoma, 1 suspect):** `RET055OD`, `RET093OD`, `RET268OD` — placed in `"rejected_no_pred"` column, counted as false negatives for their true class, excluded from ECE/Brier/AUC (`n_excluded_no_probs = 3`).
- **Per-class summary (`s11`):** `healthy` (`F1 0.809`, `rec 0.820`), `glaucoma` (`F1 0.503`, `rec 0.471`), `suspect` (`F1 0.237`, `rec 0.235`). Suspect class remains hard to separate (consistent with Master Plan §10 risk note; never relabelled).

---

## 4. Deviations & Notes

- Parallel WP4/WP5 execution approved under `D22`.
- All `3` seeds ran cleanly in FP32 with zero cuts (`135/135` total runs, `~4.78 h` combined pure training time vs `33.47 h` conservative worst-case D6 projection).
