# WP7 Report — Fusion Suite (`B0`, `B1`, `M1`, `M2`, `C1`, `R1`) & `G4` Verdict

**Date:** `2026-12-24`  
**Status:** **`COMPLETE — G4: NEUTRAL / NEGATIVE (NOT CLAIMED)`** (`G3 = FAIL` per `D23`; `M1`/`M2` strictly **exploratory**)  
**Evidence files:** `reports/wp7/fusion_eval.json` (`result_sha256` inside file), `reports/wp7/calibration.json`  
**Inputs:** `WP4` `135/135` inner-OOF & outer predictions (`fold_hash = 237D0882...5FE95`) + `WP6` `K=16` TTA anatomy (`features_hash = 88F5534A...12E15`)  
**Leakage guard:** Hard patient-disjointness assertion passed across all `15` `(seed, outer_fold)` splits; visual logits in fusion training come strictly from inner-OOF encoders; all models evaluated on identical `488` eyes per seed (`3` `rejected_no_pred`, `0` visual-only fallbacks on localized eyes).

## Model Comparison (Mean Across Seeds `11, 22, 33`; 2,000 Patient-Level Bootstrap)

| Model | Macro-F1 (95% CI) | Balanced Acc | Suspect Recall | Acc (all) | AURC | Brier | ECE-10 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Majority class | `0.270402` | — | — | — | — | — | — | Reference |
| **`B1`** (visual only, raw) | **`0.502236`** (`[0.4574, 0.5408]`) | `0.4942` | `0.2108` | `0.6694` | `0.2146` | `0.5323` | `0.2068` | **Shipped (`G2: PASS`)** |
| **`B0`** (point vCDR only) | `0.509461` (`[0.4570, 0.5603]`) | `0.5375` | `0.2843` | `0.6100` | `0.2367` | `0.5273` | `0.0948` | Exploratory |
| **`M1`** (`B1` + vCDR mean) | `0.528238` (`[0.4840, 0.5695]`) | `0.5581` | `0.3529` | `0.6168` | `0.2649` | `0.5150` | `0.0749` | Exploratory |
| **`M2`** (`M1` + TTA spread) | `0.524972` (`[0.4788, 0.5673]`) | `0.5533` | `0.3284` | `0.6182` | `0.2630` | `0.5140` | `0.0675` | Exploratory |
| **`C1`** (20-perm shuffled) | `0.513743` (`p95 = 0.525239`) | — | — | — | `0.2764` | — | — | Negative control |

## Paired 2,000 Patient-Level Bootstrap Macro-F1 Differences

| Comparison | Mean Diff | 95% CI | Excludes Zero? |
|---|---:|---:|:---:|
| **`M2 − M1`** | **`-0.003163`** | `[-0.014869, +0.007535]` | **`False`** |
| `M2 − B1` | `+0.022774` | `[-0.024491, +0.069786]` | `False` |
| `M1 − B1` | `+0.025937` | `[-0.018582, +0.071337]` | `False` |

## `G4` Gate Check (`docs/GlaucoTrust Master Plan.md` §9)

| Condition | Result |
|---|:---:|
| `G3` passed | **`False`** (`D23`) |
| 95% CI of `M2 − M1` excludes zero | **`False`** |
| `M2` beats `C1` 95th percentile (`0.525239`) | **`False`** (`0.524972 < 0.525239`) |
| **Overall `G4` verdict** | **`NEUTRAL_OR_NEGATIVE_G3_FAILED`** |

**Bundle decision:** Ship **`B1`** (visual-only) with cross-fitted inner-OOF median temperature **`T = 3.32148`** and 80%-coverage max-prob threshold **`0.488059`** (`reports/wp7/calibration.json`).

## `R1` Selective Referral Comparison (`80%` target coverage, exploratory `M2`)

| Referral Signal | AURC (lower better) | Acc @ 80% (threshold alone) | Coverage w/ forced referrals |
|---|---:|---:|---:|
| Calibrated max probability | **`0.262967`** | **`0.676068`** | `0.795082` |
| `vCDR std` (TTA spread) | `0.365136` | `0.645299` | `0.795082` |

Calibrated max probability strongly outperforms `vCDR std` for selective referral (`ΔAURC = -0.102169`).
