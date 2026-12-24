# WP5 Report — Chákṣu-only Disc/Cup Segmenter & Zero-Shot `S0` Evaluation (`G3: FAIL`)

**Date:** `2026-12-24`  
**Status:** **`G3: FAIL`** — **`D4` STRICTLY ENFORCED (NO PAPILA-INFORMED RETRY PERFORMED)**  
**WP / commit:** WP5 / code executed at pinned commit `4ef1cf5382a9f467ca8b15f28d143cfaff038a20` (GitHub CI `51553248860`: `success`)  
**Kaggle kernel:** `bharadwajakshith/glaucotrust-wp5-segmenter-s0` v1 (`NvidiaTeslaT4`, private, Python `3.12.15`, `torch 2.11.0+cu130`, `CUDA 13.0`)  
**Governing decisions:** Master Plan §§5.1, 5.2, 6 (`S0`), 9 (`WP5`/`G3`), 10; `D4` (strictly no G3 retry), `D11 §C`, `D12`, `D20`, `D22`.

---

## 1. Files Changed / Evidence Added

- `reports/WP5.md` (this report)
- `reports/wp5/segmenter_train_metrics.json` (SHA-256 `F1FB54991C36CC8C9D4700E1AD3192572FE387BD098BC00725C438614151D94A`)
- `reports/wp5/s0_eval_summary.json` (SHA-256 `1EF97FC0FE52B0381935204E3F2E104A6E7FC54C3FA7A81DCAA54A4D07840760`)
- `reports/wp5/s0_eval_per_eye.csv` (SHA-256 `A49F0AEE3840EEE2C8B8AAC2085177087876C9025C4A18262E729BC0CE4DA956`)

*(No model weights, datasets, or patient images committed to Git. `segmenter.safetensors` remains stored privately in Kaggle kernel output.)*

---

## 2. Run IDs, Config & Checksum Provenance

| Artifact | Identifier / SHA-256 |
|---|---|
| Git commit executed | `4ef1cf5382a9f467ca8b15f28d143cfaff038a20` |
| Kaggle kernel run | `bharadwajakshith/glaucotrust-wp5-segmenter-s0` (v1, `COMPLETE`) |
| Chákṣu v2 Option A `split_hash` | `9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127` |
| Segmenter config hash | `B115A0C9B55C7ED70E1842FE2EEB37EB9533BCF831C62C4E4BA69992471C9FC2` |
| Approved G1 localiser (`localizer_d21.safetensors`) | `36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801` |
| Trained WP5 segmenter (`segmenter.safetensors`) | `F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020` |
| `papila_paths_in_train_or_val` | **`0`** (hard-asserted by `_assert_no_papila()` in `scripts/train_segmenter.py`) |
| Training runtime | `5,587.33 s` (`1.552 h`), `best_epoch = 64 / 79` (early stop, `patience = 15`) |
| End-to-end kernel runtime | `7,344 s` (`2.04 h` wall clock including env setup, training, and zero-shot `S0` eval) |
| Config | `smp.Unet` (`efficientnet-b0`, `imagenet`), 2 ch `[disc, cup]`, `512×512`, `0.5*soft_dice(eps=1e-6)+0.5*bce`, AdamW `lr=3e-4`, `wd=1e-4`, `bs=8`, `seed=42`, Chákṣu v2 `STAPLE` (`train=1,143`, `val=202`) |

---

## 3. In-Domain Chákṣu v2 Validation Results (`n = 202`, `best_epoch = 64`)

| Subset | Disc Dice | Cup Dice | Mean Dice |
|---|---|---|---|
| **Overall (`n = 202`)** | **`0.97621`** | **`0.92058`** | **`0.94839`** |
| Bosch (`n = 22`) | `0.97714` | `0.92640` | `0.95177` |
| Forus (`n = 19`) | `0.97577` | `0.90475` | `0.94026` |
| Remidio (`n = 161`) | `0.97613` | `0.92165` | `0.94889` |

Convergence was clean (`epoch 1`: `train_loss 0.42743`, `val_mean_dice 0.92426`; `epoch 64`: `val_mean_dice 0.94839`; `epoch 79`: `train_loss 0.01909`, `val_loss 0.03530`, `val_mean_dice 0.94750`).

---

## 4. `G3` Zero-Shot `S0` Pass Criteria on PAPILA v2 (`n = 488` eyes)

| Criterion (Master Plan §9, mean over `exp1` & `exp2`) | Threshold | `exp1` | `exp2` | Mean / Actual | Status | Evidence File |
|---|---|---|---|---|---|---|
| Disc Dice | `>= 0.90` | `0.92029` | `0.87836` | **`0.89932`** (`-0.00068`) | **`FAIL`** | `reports/wp5/s0_eval_summary.json` |
| Cup Dice | `>= 0.75` | `0.52030` | `0.49426` | **`0.50728`** (`-0.24272`) | **`FAIL`** | `reports/wp5/s0_eval_summary.json` |
| vCDR MAE | `<= 0.10` | `0.18973` | `0.19237` | **`0.19105`** (`+0.09105`) | **`FAIL`** | `reports/wp5/s0_eval_summary.json` |
| Valid rate | `>= 0.90` | — | — | **`0.99385`** (`485 / 488`) | **`PASS`** | `reports/wp5/s0_eval_summary.json` |
| No PAPILA path in train/val | `0` | — | — | **`0`** | **`PASS`** | `reports/wp5/segmenter_train_metrics.json` |
| **Overall `G3` Gate** | All 4 met | — | — | **1 / 4 met** | **`FAIL`** | `reports/wp5/s0_eval_summary.json` |

- **Invalid / excluded vCDR eyes (`n = 3`, all `localization_failed` from G1-approved localiser; none from segmenter mask rules):** `RET055OD`, `RET093OD`, `RET268OD`. Per `D11 §C`, those 3 eyes carry `Dice = 0`, `IoU = 0`, undefined vCDR (`n_vcdr_undefined_exp1 = 3`, `n_vcdr_undefined_exp2 = 3`), and remain in all denominators.
- **Additional summary metrics:** `disc_iou_avg = 0.82489`, `cup_iou_avg = 0.37068`.

---

## 5. Diagnostic Analysis (Non-Tuning — Code Integrity Checked)

**Code-bug audit performed before concluding domain shift:**
- Channel ordering verified identical between `scripts/train_segmenter.py` (`[disc, cup]`) and `scripts/eval_seg.py` (`probs[0]` = disc, `probs[1]` = cup).
- ImageNet normalization (`imagenet_normalize`), mask polarity (`expected_fg = 255`, `arr2 > 127`), crop geometry (`extract_square_crop`), and `D12` bilinear inverse warping verified consistent.
- High disc Dice (`exp1 = 0.92029`) and strong vCDR rank correlation (`r = 0.7755` / `0.7745`) confirm no inversion, transposition, or channel swap.

**Descriptive vCDR distribution (`n = 485` valid eyes):**

| Comparison | `n` | Pred mean (med) | GT mean (med) | Bias (`pred - GT`) | MAE | `pred > GT` | Pearson `r` |
|---|---|---|---|---|---|---|---|
| Pred vs `exp1` | `485` | `0.5488` (`0.5362`) | `0.3668` (`0.3597`) | **`+0.1820`** (med `+0.1749`) | `0.1897` | `95.1%` | `0.7755` |
| Pred vs `exp2` | `485` | `0.5488` (`0.5362`) | `0.3634` (`0.3475`) | **`+0.1854`** (med `+0.1765`) | `0.1924` | `95.5%` | `0.7745` |
| Inter-expert (`exp1` vs `exp2`) | `488` | — | — | `+0.0035` | `0.0363` | — | `0.9536` |

**Interpretation:** While the segmenter reaches `0.976` disc Dice and `0.921` cup Dice on held-out Chákṣu v2 images across all 3 cameras, zero-shot transfer to PAPILA v2 shows a **systematic `+0.182` to `+0.185` upward vCDR shift** on **`~95%` of eyes** (e.g., eyes with small PAPILA cups `0.10–0.14` are predicted around `0.49–0.53`). This is consistent with a severe **cross-dataset optic cup definition / annotation convention shift** between Chákṣu's 5-expert `STAPLE` cup masks and PAPILA's 2 European ophthalmologists, alongside camera/domain shift to Topcon TRC-NW400.

*(Per `D4` and `D21`, zero PAPILA-informed tuning or retry was performed.)*

---

## 6. Commands Run & Raw Unedited Output (Tail)

```json
{
  "timestamp_utc": "2026-12-24T11:20:39.490838+00:00",
  "evaluation": "wp5_s0_zero_shot_papila_v2",
  "d4_strict_no_g3_retry": true,
  "localizer_checkpoint_sha256": "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801",
  "segmenter_checkpoint_sha256": "F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020",
  "n_eyes": 488,
  "localization_failed_count": 3,
  "valid_count": 485,
  "valid_rate": 0.99385,
  "n_vcdr_undefined_exp1": 3,
  "n_vcdr_undefined_exp2": 3,
  "disc_dice_exp1": 0.92029,
  "disc_dice_exp2": 0.87836,
  "disc_dice_avg": 0.89932,
  "cup_dice_exp1": 0.5203,
  "cup_dice_exp2": 0.49426,
  "cup_dice_avg": 0.50728,
  "disc_iou_avg": 0.82489,
  "cup_iou_avg": 0.37068,
  "vcdr_mae_exp1": 0.18973,
  "vcdr_mae_exp2": 0.19237,
  "vcdr_mae_avg": 0.19105,
  "g3_checks": {
    "disc_dice_ge_0_90": false,
    "cup_dice_ge_0_75": false,
    "vcdr_mae_le_0_10": false,
    "valid_rate_ge_0_90": true
  },
  "g3_all_criteria_met": false,
  "invalid_eyes_count": 3,
  "invalid_eyes": [
    {"image_id": "RET055OD", "reason": "localization_failed"},
    {"image_id": "RET093OD", "reason": "localization_failed"},
    {"image_id": "RET268OD", "reason": "localization_failed"}
  ]
}
```

```
WP5_PIPELINE_COMPLETE
```

---

## 7. Deviations & Not Done / Problems

- **Deviations:** Parallel execution of WP4 and WP5 approved under `D22`. External dataset `Chákṣu v2` (`STAPLE`) approved under `D20` replacing `REFUGE1`.
- **No retry performed:** `D4` (and `D21`) strictly forbid a PAPILA-informed retry at G3.
- **Not done / stopped at gate:** WP6 and WP7 have **NOT** started. `G3` is **`FAIL`** and has **NOT** been approved.

---

## 8. Questions for the Human

1. **G3 disposition:** Confirm accepting **`G3: FAIL`** with **no retry** (per `D4`), so anatomy is reported negative and `M1`/`M2` are labelled exploratory (per Master Plan §§9–10; note `B1`, calibration, and referral still ship) — **OR** explicitly instruct whether to take any separate action (e.g., evaluate a different publicly licensed external dataset such as `REFUGE1` if permission is obtained, without tuning on PAPILA).
2. **WP4 continuation:** `glaucotrust-wp4-b1-s11` is already `COMPLETE` (45/45 runs, `1.54 h`), and `glaucotrust-wp4-b1-s22` is currently `RUNNING` (launched before `G3` finished). Confirm whether to launch `glaucotrust-wp4-b1-s33` after `s22` to complete the full 135-run `B1` baseline (independent of `G3`).
