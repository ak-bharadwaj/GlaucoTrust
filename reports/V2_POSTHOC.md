# GlaucoTrust `v2, post-hoc` Classifier Experiment Report

> **Label:** **`v2, post-hoc`**  
> **Baseline preserved unchanged:** `WP4` `B1` (`reports/WP4.md`, `reports/wp4/b1_outer_eval.json`, `reports/test_ledger.csv` row 1). All original study outputs (`WP0`–`WP9`, `G1`–`G4`, `EXTENSION_REPORT.md`) remain untouched.  
> **Outcome:** **Negative (`v2_posthoc_R1_cosine` underperformed `B1`: mean macro-F1 `0.468443` vs `0.502236`, delta `-0.033793`).** The offline local app retains the validated `B1` classifier bundle.

---

## 1. Anti-Leakage Protocol & Compute Budget

- **Pre-committed recipe list:** [`docs/V2_RECIPE.md`](../docs/V2_RECIPE.md) and [`configs/v2_recipes.yaml`](../configs/v2_recipes.yaml) committed in **`1760d06`** *before* training. Trainer committed in **`41f3a50`**.
- **Identical data & splits:** `PAPILA v2` (`488` eyes), G1-approved `localizer_d21.safetensors` (`36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801`), `3` unlocalised eyes (`RET055OD`, `RET093OD`, `RET268OD`) accounted as `"rejected_no_pred"` (`D9`), WP2 `fold_hash = 237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95`, seeds `[11, 22, 33]`, FP32.
- **Inner-fold selection only:** All 6 candidate recipes were scored strictly on `seed 11` `5 × 4` inner folds (**zero outer-test peeking**).
- **Single outer-test evaluation:** Winning recipe `R1_cosine` was refit across `3` seeds × `5` outer folds (`median_best_epoch = 8` from inner screening) and scored **once** via `scripts/evaluate_outer.py`, appending **row 2** to [`reports/test_ledger.csv`](test_ledger.csv).

### GPU Usage (Tesla T4, cap `10.0 h`)

| Run ID (private Kaggle) | Purpose | GPU Seconds | GPU Hours | Status |
|---|---|---:|---:|---|
| `bharadwajakshith/glaucotrust-v2-posthoc-screen` | `R1/R2/R3` (`o0–o4`), `R5` (`o0–o2`) inner folds | `18,011.922` | `5.0033` | `CANCEL_ACKNOWLEDGED` (5h session cap; 18/20 fold files saved) |
| `bharadwajakshith/glaucotrust-v2-screen-r5-tail` | `R5` (`o3–o4`) inner folds | `4,986.878` | `1.3852` | `COMPLETE` |
| `bharadwajakshith/glaucotrust-v2-posthoc-final` | `R1_cosine` `3` seeds × `5` outer folds + demo refit | `1,857.824` | `0.5161` | `COMPLETE` |
| **Total `v2, post-hoc`** | **All screening + final + demo refit** | **`24,856.624`** | **`6.9046`** | **Within `10.0 h` cap** |

*(Account weekly quota after runs: `24,856.624 s / 108,000 s`; refresh `2027-01-02T00:00:00Z`.)*

---

## 2. Inner-Fold Screening Results (`seed 11`, `5 × 4` Inner Folds, `v2, post-hoc`)

Evidence: [`reports/v2/v2_screen_summary.json`](v2/v2_screen_summary.json).

| Recipe ID | Architecture | Size | Aug | LR Schedule | TTA | Mean Inner Macro-F1 | Per-Outer-Fold Inner-OOF | Med Best Ep |
|---|---|---:|---|---|---|---:|---|---:|
| **`R1_cosine`** *(winner)* | `efficientnet_b0` | `384` | Standard | Cosine `1e-4 → 1e-6` | None | **`0.526291`** | `[0.5637, 0.5044, 0.5232, 0.5173, 0.5229]` | **`8`** |
| `R2_strong_aug_cos` | `efficientnet_b0` | `384` | Strong | Cosine `1e-4 → 1e-6` | None | `0.507214` | `[0.5612, 0.5080, 0.5331, 0.4412, 0.4926]` | `11` |
| `R6_ens_effb0_convnext_tta` | `effb0 + convnext_tiny` | `448` | Strong | Cosine | H-flip | `0.506925` | `[0.5418, 0.4771, 0.5354, 0.4868, 0.4936]` | `10 / 7` |
| `R3_size448_strong_cos` | `efficientnet_b0` | `448` | Strong | Cosine `1e-4 → 1e-6` | None | `0.501077` | `[0.5418, 0.4926, 0.5182, 0.4864, 0.4665]` | `10` |
| `R4_size448_flip_tta` | `efficientnet_b0` | `448` | Strong | Cosine `1e-4 → 1e-6` | H-flip | `0.486602` | `[0.5418, 0.4673, 0.5035, 0.4620, 0.4585]` | `10` |
| `R5_convnext_tiny_448` | `convnext_tiny` | `448` | Strong | Cosine `5e-5 → 1e-6` | None | `0.437125` | `[0.3565, 0.4115, 0.4570, 0.4746, 0.4860]` | `7` |

Diagnostic note: horizontal-flip TTA **slightly lowered** inner macro-F1 on every single-model recipe (`R1: 0.5263 → 0.5185`, `R2: 0.5072 → 0.4779`, `R3: 0.5011 → 0.4866`, `R5: 0.4371 → 0.4281`), and `convnext_tiny` at `448` overfit/underperformed on `~290` training eyes per inner fold (`0.4371`).

Inner-OOF temperature scaling for `R1_cosine` ([`reports/v2/r1_cosine_temperature.json`](v2/r1_cosine_temperature.json)): per-fold `T = [3.02416, 3.48091, 2.67664, 4.07837, 3.26899]`, **median `T = 3.26899`**, mean `ECE-10`: `0.20203 → 0.06008`.

---

## 3. Single Outer-Test Evaluation (`v2, post-hoc`) vs `B1`

Evidence: [`reports/v2/v2_outer_eval.json`](v2/v2_outer_eval.json) (`result_sha256 = 560C3C711AE47A91A78C336CF429D247902EB68D55EB70ADC82B8C5A705543A3`) vs [`reports/wp4/b1_outer_eval.json`](wp4/b1_outer_eval.json) (`result_sha256 = AFD9BE6EF04CF8EF7DF006CCD6ED3ED3731B2B2F9207E8F6B710409A2743C133`). Both evaluated on the exact same `488` eyes × `3` seeds (`11, 22, 33`), `3` rejected (`RET055OD`, `RET093OD`, `RET268OD`), majority-class `macro-F1 = 0.270402`.

| Metric (mean across seeds `11, 22, 33`) | `B1` (WP4, original) | `v2, post-hoc` (`R1_cosine`) | Delta (`v2 − B1`) |
|---|---:|---:|---:|
| **Macro-F1** (95% patient bootstrap CI) | **`0.502236`** (`[0.4574, 0.5408]`) | `0.468443` (`[0.4228, 0.5107]`) | **`-0.033793`** |
| **Balanced Accuracy** | **`0.494237`** | `0.464748` | `-0.029489` |
| **Suspect Recall** | `0.210784` | **`0.215686`** | `+0.004902` |
| **Accuracy (all 488 eyes)** | **`0.669399`** | `0.625683` | `-0.043716` |
| **AURC** (lower is better) | **`0.214628`** | `0.247753` | `+0.033125` |
| **Brier** (uncalibrated, lower is better) | **`0.532302`** | `0.563091` | `+0.030789` |
| **ECE-10** (uncalibrated, lower is better) | **`0.206793`** | `0.215808` | `+0.009015` |

### Per-Seed Outer-Test Breakdown (`v2, post-hoc` `R1_cosine`)

| Seed | Macro-F1 | Balanced Acc | Suspect Recall | Acc (all) | AURC | Brier | ECE-10 | Macro OvR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s11` | `0.470695` | `0.467717` | `0.220588` | `0.629098` | `0.255360` | `0.571801` | `0.218001` | `0.690780` |
| `s22` | `0.456811` | `0.451112` | `0.161765` | `0.627049` | `0.231711` | `0.547941` | `0.225808` | `0.695777` |
| `s33` | `0.477822` | `0.475416` | `0.264706` | `0.620902` | `0.256189` | `0.569530` | `0.203614` | `0.686898` |

### Interpretation
`R1_cosine` won inner-fold screening (`0.526291`, `med_ep = 8`) but dropped `-0.058` from inner OOF to outer test (`0.468443`), underperforming `B1` (`0.502236`, constant `lr=1e-4`, `med_ep = 13`). Two direct factors from the logs: (1) noisy early stopping on small ~97-eye inner validation folds yielded `best_epoch` ranging from `3` to `24` (median `8`), and (2) cosine decay to `1e-6` over only `8` epochs attenuated learning compared to `B1`'s `13` constant-LR epochs. All results are reported honestly; no post-hoc second outer-test run was performed.

---

## 4. Private All-PAPILA Demo Refit (`v2`, Unscored, Not Shipped)

- Archived privately in gitignored `models_local/classifier_v2_posthoc_r1_cosine.safetensors` (`16,246,716 B`, SHA-256 `63BCE11A921F9D4A1FFFB81AA710072D2A7A4B3D6F41F6C8590E043242C1205F`).
- Metadata: [`reports/v2/demo_v2_meta.json`](v2/demo_v2_meta.json) (balanced weights `[0.486948, 1.879845, 2.412935]` on `[332, 86, 67]`, `8` epochs; training-set scores never computed).
- **Offline web app default remains `WP4` `B1`** (`classifier_b1_demo.safetensors`, `T = 3.32148`, `bundle_local/`), which scored higher on outer test. `setup.ps1` was updated to keep `B1` as the default bundle assembly.
