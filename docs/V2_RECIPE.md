# GlaucoTrust `v2, post-hoc` Classifier Recipe Specification

> **Status:** `COMMITTED BEFORE TRAINING (v2, post-hoc)`  
> **Date:** `2026-12-26`  
> **Baseline preserved unchanged:** `WP4` `B1` (`reports/WP4.md`, `reports/wp4/b1_outer_eval.json`: mean `macro-F1 = 0.502236`, 95% CI `[0.457421, 0.540779]`, single outer-test ledger row 1). **All original results remain untouched.**  
> **Label:** Every new metric produced under this specification is explicitly labelled **`"v2, post-hoc"`**.

---

## 1. Selection & Anti-Leakage Rules (Strict)

- **Identical data & splits:** Same `PAPILA v2` `488` eyes, same G1-approved `localizer_d21.safetensors` (`36A5C493...`) crops (`3` unlocalised eyes `RET055OD`, `RET093OD`, `RET268OD` stay as `"rejected_no_pred"` per `D9`), same WP2 `fold_hash = 237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95`, same split seeds **`11, 22, 33`**, `5` outer × `4` inner folds.
- **Inner-fold selection ONLY:** All candidate recipes below are compared strictly on **inner validation macro-F1** (`seed 11`, `5` outer folds × `4` inner folds = `20` inner-val evaluations across the `outer-train` eyes — **ZERO outer-test peeking!**).
- **Single outer-test evaluation:** After locking the winning recipe from inner folds only, train the winning recipe across all `3` seeds (`11, 22, 33`) × `5` outer folds (FP32, `seed 42` training seed), and score the outer test **ONCE** via `scripts/evaluate_outer.py`, appending **row 2** to `reports/test_ledger.csv` (`model_id = "v2_posthoc_<winner>"`). Report beside `B1` **even if it is not better**.
- **GPU budget cap:** **`10.0` GPU hours total** (screening + final 3-seed run + all-PAPILA `v2` demo refit).

---

## 2. Pre-Committed Candidate Recipe List (All 5 Requested Ingredients)

| Recipe ID | Architecture(s) | Input Size | Augmentation | LR Schedule (`head 5 ep @ 1e-3`, then `<= 40 ep`, `patience 8`) | Inference TTA |
|---|---|---:|---|---|---|
| `R0_b1_ref` | `efficientnet_b0` | `384` | Standard (`hflip`, `±10°`, bri/con `±0.15`) | Constant `lr=1e-4` (existing `WP4` inner-OOF ref) | Single view |
| `R1_cosine` | `efficientnet_b0` | `384` | Standard | **Cosine annealing** (`1e-4 → 1e-6`, `T_max=40`) | Single view |
| `R2_strong_aug_cos` | `efficientnet_b0` | `384` | **Stronger** (`hflip`, `±15°`, random scale/crop `0.85–1.0`, bri/con `±0.25`, sat `±0.15`, hue `±0.03`) | Cosine (`1e-4 → 1e-6`) | Single view |
| `R3_size448_strong_cos` | `efficientnet_b0` | **`448`** | Stronger | Cosine (`1e-4 → 1e-6`) | Single view |
| `R4_size448_flip_tta` | `efficientnet_b0` | `448` | Stronger | Cosine (`1e-4 → 1e-6`) | **Horizontal-flip TTA** (avg logits) |
| `R5_convnext_tiny_448` | **`convnext_tiny`** | `448` | Stronger | Cosine (`5e-5 → 1e-6`) | Single view |
| `R6_ens_effb0_convnext_tta` | **Ensemble:** `efficientnet_b0` + `convnext_tiny` | `448` | Stronger | Cosine (above) | **Flip TTA** + equal-weight logit average |

*(Note: flip-TTA recipes `R4` and any ensemble `R6` evaluate cleanly during inner screening by saving each inner fold's validation logits for both original and flipped views — zero duplicate training! For `R1/R2/R3`, we also record single-view vs flip-TTA inner macro-F1 transparently; only the single highest-scoring pre-listed recipe enters final 3-seed evaluation.)*

## 3. Screening Execution Budget Estimate (`Tesla T4`, FP32)
- `R1_cosine` (`s11`, `20` inner fits): `~0.55 h`
- `R2_strong_aug_cos` (`s11`, `20` inner fits): `~0.55 h`
- `R3_size448_strong_cos` (+ `R4` flip TTA zero extra train cost, `s11`, `20` inner fits): `~0.80 h`
- `R5_convnext_tiny_448` (+ `R6` ensemble zero extra train cost, `s11`, `20` inner fits): `~1.30 h`
- **Winning recipe final 3-seed outer refits (`s11, s22, s33`, `15` outer folds + inner OOF for temperature) + all-PAPILA `v2` demo refit:** `~2.0–3.5 h`
- **Total estimated:** **`~5.2–6.7 GPU h` (well within `10.0 GPU h` cap).**
