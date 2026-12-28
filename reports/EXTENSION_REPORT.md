# Post-Hoc Extension Report — How Many `vCDR` Values Make a Chákṣu-Trained Segmenter Usable?

**Date:** `2026-12-26`  
**Protocol:** `docs/EXTENSION.md` (frozen commit `88cf104` / `ffa71b1` **before** running GPU arms)  
**Disclosure:** **Post-hoc, PAPILA-informed. NO novel-algorithm claim.** Credits **Meng et al. (2023, 2024)**, **Bateson et al. (2020, 2021)**, and **Kervadec et al. (2019)**. All original main-study results and **`G3 = FAIL`** remain unchanged.  
**Success criterion:** `vCDR MAE <= 0.10` in **`>= 97.5%` of draws**.  
**Evidence files:** `reports/extension/cpu_arms_summary.json`, `reports/extension/gpu_arms_summary.json`, `reports/extension/chaksu_holdout_bosch_summary.json`, `reports/extension/chaksu_holdout_forus_summary.json`.

---

## 1. Key Scientific Finding (Site / Grading Convention vs Camera Hardware)

| Transfer Scenario | Unseen Camera? | Different Grading Panel? | Zero-Shot `vCDR` Bias | Zero-Shot `vCDR` MAE | Zero-Shot Cup Dice | Zero-Shot Disc Dice |
|---|:---:|:---:|---:|---:|---:|---:|
| **Chákṣu (`Remidio+Forus`) → `Bosch`** (`n=145`) | Yes | **No** (same `STAPLE`) | **`-0.00231`** | **`0.03213`** | **`0.91838`** | `0.97867` |
| **Chákṣu (`Remidio+Bosch`) → `Forus`** (`n=126`) | Yes | **No** (same `STAPLE`) | **`-0.00287`** | **`0.03937`** | **`0.90067`** | `0.97652` |
| **Chákṣu (all 3) → `PAPILA v2`** (`n=485` valid) | Yes | **Yes** (`exp1`/`exp2`) | **`+0.1820 / +0.1854`** | **`0.19105`** | **`0.50728`** | `0.89932` |

Holding the grading protocol constant while changing cameras inside Chákṣu leaves zero-shot `vCDR` virtually **unbiased (`≈ -0.002`)** with cup Dice **`0.90–0.92`**. Transferring across sites and grading panels (`Chákṣu → PAPILA`) introduces a **`+0.182–0.185` systematic bias**, which is **consistent with optic cup annotation convention shift** (rather than camera hardware alone) as a major contributor to `G3: FAIL`. Because site, patient population, and grading panel vary together, this observational comparison does not establish causality.

*(Closing batch `D25` note: frozen segmenter plus scalar calibration layer is primary; decoder/mask tuning are comparisons. Image-free local-mean baseline on the identical frozen draws `draws_seed20261224.json` scored `K=5: 0.13246`, `K=10: 0.12830`, `K=20: 0.12546`, `K=50: 0.12402`, all `0.0% <= 0.10`, `AUC = 0.50` — see `reports/extension/local_mean_baseline.json`.)*

---

## 2. PAPILA v2 Results (`485` valid eyes; `K` counts patients, 2 eyes/patient)

| Arm | `K` | `n_draws` | Mean MAE | `p97.5` MAE | `% <= 0.10` | Pass? | Cup Dice | G-vs-H AUC |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| Zero-shot (`K=0`, full-res) | `0` | `1` | `0.19105` | `0.19105` | `0.0%` | `FAIL` | `0.50728` | `0.83828` |
| **Offset** (CPU) | `5` | `500` | `0.09501` | `0.12127` | `81.0%` | `FAIL` | `0.50728`* | `0.83807` |
| **Offset** (CPU) | `10` | `500` | `0.09214` | `0.10690` | `92.0%` | `FAIL` | `0.50728`* | `0.83850` |
| **Offset** (CPU) | `20` | `500` | `0.09039` | `0.09968` | `97.4%` | `FAIL` | `0.50728`* | `0.83869` |
| **Offset** (CPU) | `50` | `500` | **`0.08927`** | **`0.09347`** | **`100.0%`** | **`PASS`** | `0.50728`* | `0.83890` |
| **Linear** (CPU) | `5` | `500` | `0.08587` | `0.13389` | `88.6%` | `FAIL` | `0.50728`* | `0.82187` |
| **Linear** (CPU) | `10` | `500` | `0.08051` | `0.10442` | `96.2%` | `FAIL` | `0.50728`* | `0.83713` |
| **Linear** (CPU) | `20` | `500` | **`0.07783`** | **`0.09257`** | **`98.8%`** | **`PASS`** | `0.50728`* | `0.83869` |
| **Linear** (CPU) | `50` | `500` | **`0.07574`** | **`0.08026`** | **`100.0%`** | **`PASS`** | `0.50728`* | `0.83890` |
| **Cup threshold** (GPU) | `5` | `500` | `0.16502` | `0.16634` | `0.0%` | `FAIL` | `0.54448` | `0.82810` |
| **Cup threshold** (GPU) | `10` | `500` | `0.16478` | `0.16691` | `0.0%` | `FAIL` | `0.54477` | `0.82847` |
| **Cup threshold** (GPU) | `20` | `500` | `0.16462` | `0.16757` | `0.0%` | `FAIL` | `0.54519` | `0.82852` |
| **Cup threshold** (GPU) | `50` | `500` | `0.16470` | `0.16999` | `0.0%` | `FAIL` | `0.54502` | `0.82848` |
| **Number-only decoder** (GPU) | `5` | `373`† | `0.11429` | `0.14446` | `15.28%` | `FAIL` | `0.54487` | **`0.80328`** |
| **Number-only decoder** (`K=10,20,50`) | — | `0`† | — | — | — | `NOT RUN` | — | — |
| **Mask fine-tune** (`K=5,10,20,50`) | — | `0`† | — | — | — | `NOT RUN` | — | — |

*\*Scalar-only calibration leaves masks unchanged. †`glaucotrust-ext-vcdr-gpu` hit its pre-set `4.0 h` wall-clock cap at `draw 373` of `K=5` (`number_only_decoder`), so `K=10,20,50` and `mask_finetune` did not run (disclosed transparently; zero method tuning).*

**Why `cup_threshold` & `number_only_decoder` underperformed simple linear calibration:**
- `cup_threshold` saturated at the maximum grid value (`median_selected_tau = 0.99` at every `K`), proving the segmenter's over-confident cup probability plateau cannot be corrected by thresholding alone (`MAE` stalled at `0.165`).
- `number_only_decoder` at `K=5` reduced `MAE` (`0.191 → 0.114`) and slightly raised cup Dice (`0.510 → 0.545`), **but degraded disc Dice (`0.905 → 0.880`) and glaucoma-vs-healthy AUC (`0.839 → 0.803`)** — distorting discriminative ranking relative to simple **linear post-hoc calibration**, which achieved **`MAE 0.078` (`98.8% <= 0.10`) at `K = 20` patients** while preserving AUC (`0.839`).

---

## 3. Chákṣu Leave-One-Camera-Out Hold-Outs (`K` counts images where patient IDs missing; `Bosch P<n>` grouped)

Both `Bosch` (`glaucotrust-ext-holdout-bosch`, `best_epoch=13`, `val disc=0.97541 / cup=0.92424`) and `Forus` (`glaucotrust-ext-holdout-forus`, `best_epoch=23`, `val disc=0.97616 / cup=0.92294`) **passed `>= 97.5%` at every arm and every `K` tested** (`glaucoma_vs_healthy_auc = N/A` — no diagnosis labels in Chákṣu `STAPLE` bundle):

- **`Bosch` target (`n=145`):** zero-shot `MAE 0.03213`, `bias -0.00231`, `cup Dice 0.91838`. `offset` (`K=5..50`: `MAE 0.0354..0.0326`, `100%`), `linear` (`0.0409..0.0331`, `99.4%..100%`), `cup_threshold` (`0.0348..0.0324`, `100%`, cup Dice `0.9147..0.9178`), `number_only_decoder` (`K=5/10/20`: `n=100`, `K=50`: `n=70` cap; `MAE 0.0345..0.0325`, `100%`, cup Dice `0.9176..0.9188`), `mask_finetune` (`K=5/10/20`: `n=20`; `MAE 0.0337..0.0328`, `100%`, cup Dice `0.9179..0.9208`; `K=50` hit 3.5h cap).
- **`Forus` target (`n=126`):** zero-shot `MAE 0.03937`, `bias -0.00287`, `cup Dice 0.90067`. `offset` (`K=5..50`: `MAE 0.0441..0.0398`, `100%`), `linear` (`0.0515..0.0405`, `98.4%..100%`), `cup_threshold` (`0.0421..0.0397`, `100%`, cup Dice `0.8965..0.9001`), `number_only_decoder` (`K=5/10/20`: `n=100`, `K=50`: `n=44` cap; `MAE 0.0421..0.0383`, `100%`, cup Dice `0.9000..0.9020`), `mask_finetune` (`K=5/10/20`: `n=20`; `MAE 0.0418..0.0380`, `100%`, cup Dice `0.9002..0.9046`; `K=50` hit 3.5h cap).
- **Important practical lesson:** When a model is already unbiased (`|bias| < 0.003`), adapting on very small `K = 5` slightly **increases** MAE by adding estimation variance (`0.032 → 0.041` on `Bosch`, `0.039 → 0.052` on `Forus`). Check bias before calibrating.

---

## 4. Excluded Second-Site Datasets
- **Drishti-GS:** Official host (`cvit.iiit.ac.in`) unreachable (DNS `Errno 11001` on two attempts, `2026-12-24`); excluded.
- **`RIM-ONE DL`:** Official README forbids adding other databases to train or tune; excluded.
