# WP8 Report — Reliability, Calibration, Referral, Grad-CAM & `R2` Corruptions

**Date:** `2026-12-26`  
**Status:** **`COMPLETE`**  
**Kaggle run:** `bharadwajakshith/glaucotrust-wp8-r2-wp9-demo` v1 (`NvidiaTeslaT4`, private, commit `356cf1d`, `~1.48 h` wall clock)  
**Evidence files:** `reports/wp8/r2_corruptions.json`, `reports/wp8/gradcam_check.json`, `reports/wp8/reliability_summary.json`, `reports/wp7/calibration.json`

## 1. Calibration Summary (`B1` Visual-Only, `T = 3.32148`)
- Inner-OOF median temperature fitted across `15` `(seed, outer_fold)` runs (`D13`, `T in [0.05, 10.0]`): **`T = 3.32148`**, 80%-coverage max-prob threshold **`0.488059`**.
- On held-out `s11` clean outer test (`n = 488`, `3` `rejected_no_pred`):
  - **Uncalibrated (`WP4`):** `ECE-10 = 0.191853`, `Brier = 0.519462`, `AURC = 0.209749`, `macro-F1 = 0.516331`.
  - **Temperature-scaled (`T = 3.32148`):** **`ECE-10 = 0.054993` (`-71.3%`)**, **`Brier = 0.455979` (`-12.2%`)**, `AURC = 0.209364`, `macro-F1 = 0.516331` (exact match).

## 2. Grad-CAM Verification (`conv_head`)
- **Layer:** `conv_head` of `timm` `efficientnet_b0` (`pytorch-grad-cam`).
- **Verified:** `true` (`139,587 B`, `png_magic_ok: true`). Explains visual encoder logit only; no patient image saved or committed.

## 3. `R2` Raw-Image Corruption Robustness (`s11_o{0..4}_refit.safetensors`, `T = 3.32148`, `n = 488` eyes)
Corruptions applied to **raw images BEFORE quality gate & localiser** (`D13`). All rejected/unlocalised eyes stay in denominators per `D9`.

| Condition | Q-Reject | Q-Review (`%`) | Loc Fail | Macro-F1 | Bal Acc | Suspect Rec | AURC | ECE-10 | Brier | `n_excl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | `0` | `19` (`3.9%`) | `3` | **`0.5163`** | `0.5088` | `0.2353` | `0.2094` | `0.0550` | `0.4560` | `3` |
| `blur_sigma_1` | `0` | `488` (`100.0%`) | `3` | `0.4964` | `0.4903` | `0.2353` | `0.2206` | `0.0314` | `0.4639` | `3` |
| `blur_sigma_2` | `0` | `488` (`100.0%`) | `3` | `0.4764` | `0.4708` | `0.1912` | `0.2272` | `0.0414` | `0.4702` | `3` |
| `blur_sigma_4` | `0` | `488` (`100.0%`) | `3` | **`0.3530`** | `0.4236` | `0.1176` | **`0.5041`** | `0.2051` | `0.7294` | `3` |
| `brightness_0.6` | `5` | `215` (`44.1%`) | `2` | `0.4190` | `0.4188` | `0.1618` | `0.3116` | `0.0408` | `0.5443` | `7` |
| `brightness_0.8` | `0` | `28` (`5.7%`) | `2` | `0.4627` | `0.4564` | `0.1471` | `0.2294` | `0.0240` | `0.4806` | `2` |
| `brightness_1.2` | `0` | `80` (`16.4%`) | `3` | `0.4588` | `0.4516` | `0.1912` | `0.2449` | `0.0316` | `0.4919` | `3` |
| `brightness_1.4` | `0` | `224` (`45.9%`) | `4` | `0.4178` | `0.4277` | `0.1471` | `0.3033` | `0.0315` | `0.5375` | `4` |
| `contrast_0.6` | `0` | `215` (`44.1%`) | `4` | `0.4342` | `0.4344` | `0.1176` | `0.2828` | `0.0439` | `0.5298` | `4` |
| `contrast_0.8` | `0` | `194` (`39.8%`) | `3` | `0.4841` | `0.4779` | `0.1912` | `0.2251` | `0.0475` | `0.4723` | `3` |
| `contrast_1.2` | `0` | `52` (`10.7%`) | `3` | `0.4649` | `0.4602` | `0.2206` | `0.2458` | `0.0394` | `0.4900` | `3` |
| `contrast_1.4` | `0` | `121` (`24.8%`) | `3` | `0.4828` | `0.4774` | `0.2206` | `0.2528` | `0.0689` | `0.4919` | `3` |
| `jpeg_q70` | `0` | `161` (`33.0%`) | `4` | `0.4454` | `0.4366` | `0.1176` | `0.2045` | `0.0495` | `0.4561` | `4` |
| `jpeg_q50` | `0` | `267` (`54.7%`) | `3` | `0.4623` | `0.4511` | `0.1912` | `0.2051` | `0.0418` | `0.4734` | `3` |
| `jpeg_q30` | `0` | `279` (`57.2%`) | `6` | `0.3936` | `0.3887` | `0.1471` | `0.2227` | `0.0463` | `0.5006` | `6` |

**Takeaway:** The fundus-masked `p01–p99` quality gate caught **100%** of Gaussian blur (`σ=1,2,4`) and `44–57%` of severe brightness, contrast, and JPEG degradation. Severe blur (`σ=4`) collapses visual performance (`macro-F1 0.516 → 0.353`, `AURC 0.209 → 0.504`).
