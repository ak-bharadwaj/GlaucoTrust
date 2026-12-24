# WP6 Report — `K=16` TTA Geometry, vCDR Features & Uncertainty Validity

**Date:** `2026-12-24`  
**Status:** **`COMPLETE`** *(anatomy negative / exploratory only per `D23`, `G3 = FAIL` unchanged)*  
**Kaggle run:** `bharadwajakshith/glaucotrust-wp6-tta-anatomy` v1 (`NvidiaTeslaT4`, private, commit `7eca56e`, `~42 min` wall clock)  
**Checkpoints:** `localizer_d21.safetensors` (`36A5C493...`), `segmenter.safetensors` (`F649AC30...`)

## Evidence & Hashes
- `reports/wp6/wp6_anatomy_features.json`
- `reports/wp6/wp6_anatomy_features.csv`
- Deterministic `features_hash`: **`88F5534A46C0314C74665C834F9B87F919536916193365F136324BEB44912E15`**
- Geometry/TTA unit tests (`tests/unit/test_anatomy.py`): **`PASS`** (exact 16 configs, round-trip Dice `>= 0.96`, synthetic circle vCDR `61/121`, invalid masks flagged, `ddof=0`, linear quantiles, `null` below `80%`).

## Coverage & Uncertainty Validity (`n = 488` eyes)
- **Available (`valid_rate >= 0.80`):** **`485 / 488`** (`99.3852%`)
- **Unavailable (`n = 3`, all `localization_failed`):** `RET055OD`, `RET093OD`, `RET268OD` (set to `null`, never `0`).
- **`vcdr_std` distribution (`n = 485`):** `mean = 0.009302`, `median = 0.007990`, `max = 0.113927`. *(Explicitly a TTA perturbation spread, NOT a confidence interval.)*

| Validation Target (`n = 485`) | Spearman `ρ` | `p`-value | Error-Detection AUROC (`|err| > 0.10`) | `|err| > 0.10` count |
|---|---:|---:|---:|---:|
| `|vcdr_mean - gt_exp1|` | **`-0.026927`** | `0.5541` | **`0.450234`** | `388 / 485` |
| `|vcdr_mean - gt_exp2|` | **`-0.038053`** | `0.4031` | **`0.434202`** | `396 / 485` |
| `|gt_exp1 - gt_exp2|` (inter-expert) | **`-0.000325`** | `0.9943` | — | — |

**Finding (negative):** Mild input-perturbation TTA spread (`vcdr_std ≈ 0.008–0.009`) is completely **uncorrelated** with the systematic `+0.182` cross-dataset cup bias and cannot detect large vCDR errors (`AUROC 0.43–0.45`, below chance `0.50`).
