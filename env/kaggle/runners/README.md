# GlaucoTrust Kaggle Runners — Complete Sequenced Rerun Guide

All **16 Kaggle runner wrapper scripts** and their `kernel-metadata.json` definitions used to produce the GlaucoTrust study, post-hoc extension, and `v2, post-hoc` runs are archived here **verbatim** (zero credentials or tokens; `py_compile` verified).

> **Note on Kaggle usernames & private datasets:** Each `kernel-metadata.json` records the original Kaggle account slug (`bharadwajakshith/...`) for exact provenance. To rerun under a different Kaggle account, update `id`, `dataset_sources`, and `kernel_sources` to match your own private dataset and kernel slugs.  
> **Note on commit SHAs:** Each runner checks out its pinned commit SHA from `https://github.com/ak-bharadwaj/GlaucoTrust.git`. If cloning a mirror repository (e.g., `shaiknaziya20/GlaucoTrust`, whose commit hashes were rewritten for identity), update `COMMIT_SHA` accordingly.  
> **Environment bootstrap:** Every runner clones the repo and executes [`../setup_py312_env.sh`](../setup_py312_env.sh) and [`../run_py312.sh`](../run_py312.sh) (isolated Python `3.12.15` environment).  
> **Authentication:** Always provide Kaggle credentials via the `KAGGLE_API_TOKEN` environment variable. Never hardcode tokens.

---

## Prerequisites Before Step `01`

1. **Private `PAPILA v2` dataset** (`glaucotrust-papila-v2-private`, licence `GPL-3.0`): upload the official Figshare v2 archive (`PAPILA.zip`, DOI `10.6084/m9.figshare.14798004.v2`, `590,857,635` B, SHA-256 `15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D`) as a **private** Kaggle dataset.
2. **Pre-WP1 D6 timing benchmark (optional rerun):** Use [`../../../scripts/benchmark_d6.py`](../../../scripts/benchmark_d6.py) on one Tesla T4 with `glaucotrust-papila-v2-private` attached (`--data-dir /kaggle/input --precision fp32 --output /kaggle/working/d6_benchmark_fp32.json`). Historical evidence is archived at [`../../../reports/d6_benchmark_fp32.json`](../../../reports/d6_benchmark_fp32.json).

---

## Exact Execution Sequence

### Phase 1 — Main Study (`WP3`–`WP9`)

| # | Folder / Script | Kaggle Kernel Slug | Accel | Pinned Commit | Inputs (`dataset` / `kernel`) | Primary Outputs & Role |
|---:|---|---|---|---|---|---|
| `01` | [`01_chaksu_prep/prepare_chaksu.py`](01_chaksu_prep/prepare_chaksu.py) | `glaucotrust-chaksu-v2-prep` | CPU | — | Downloads Figshare v2 (`CC BY 4.0`) | Extracts `1,345` `1.0_Original_Fundus_Images/` + `STAPLE` masks only |
| `02` | [`02_wp3_localizer_v1/run_wp3.py`](02_wp3_localizer_v1/run_wp3.py) | `glaucotrust-wp3-localizer-g1` | `T4` | `d588c4c` | `papila-v2-private`, `01` | Baseline `flip_only` localiser (**`G1: FAIL` `0.91701`**, history) |
| `03` | [`03_wp3_localizer_d21/run_wp3_d21.py`](03_wp3_localizer_d21/run_wp3_d21.py) | `glaucotrust-wp3-localizer-g1-d21` | `T4` | `313cf02` | `papila-v2-private`, `01` | Single `D21` retry → `localizer_d21.safetensors` (**`G1: PASS` `0.99385`**) |
| `04` | [`04_wp5_segmenter_s0/run_wp5.py`](04_wp5_segmenter_s0/run_wp5.py) | `glaucotrust-wp5-segmenter-s0` | `T4` | `4ef1cf5` | `papila-v2-private`, `01`, `03` | `segmenter.safetensors` + zero-shot `S0` (**`G3: FAIL`**, no retry) |
| `05` | [`05_wp4_b1_s11/run_wp4_s11.py`](05_wp4_b1_s11/run_wp4_s11.py) | `glaucotrust-wp4-b1-s11` | `T4` | `4ef1cf5` | `papila-v2-private`, `03` | `WP4` `B1` seed `11` (`45/45` runs + `5` refits + `D10` rerun) |
| `06` | [`06_wp4_b1_s22/run_wp4_s22.py`](06_wp4_b1_s22/run_wp4_s22.py) | `glaucotrust-wp4-b1-s22` | `T4` | `4ef1cf5` | `papila-v2-private`, `03` | `WP4` `B1` seed `22` (`45/45` runs + `5` refits) |
| `07` | [`07_wp4_b1_s33/run_wp4_s33.py`](07_wp4_b1_s33/run_wp4_s33.py) | `glaucotrust-wp4-b1-s33` | `T4` | `4ef1cf5` | `papila-v2-private`, `03` | `WP4` `B1` seed `33` (`45/45` runs + `5` refits) |
| `08` | [`08_wp6_tta_anatomy/run_wp6.py`](08_wp6_tta_anatomy/run_wp6.py) | `glaucotrust-wp6-tta-anatomy` | `T4` | `7eca56e` | `papila-v2-private`, `03`, `04` | `K=16` TTA anatomy features (`features_hash = 88F5534A...`) |
| `09` | [`09_wp8_r2_wp9_demo/run_r2_demo.py`](09_wp8_r2_wp9_demo/run_r2_demo.py) | `glaucotrust-wp8-r2-wp9-demo` | `T4` | `356cf1d` | `papila-v2-private`, `03`, `05` | `R2` corruptions + Grad-CAM check *(its unweighted demo refit is superseded by `10`)* |
| `10` | [`10_wp9_b1_demo_balanced/run_b1_demo_balanced.py`](10_wp9_b1_demo_balanced/run_b1_demo_balanced.py) | `glaucotrust-wp9-b1-demo-balanced` | `T4` | `79d489a` | `papila-v2-private`, `03` | **Balanced-weight** all-PAPILA `B1` demo refit (unscored; `A6281FAE...`) |

*(Steps `04`, `05`, `06`, `07` may run in parallel once `03` completes per `D22`.)*

**Local CPU steps after Phase 1:**
- After `05`–`07`: run [`scripts/evaluate_outer.py`](../../../scripts/evaluate_outer.py) **once** → `reports/wp4/b1_outer_eval.json` + `reports/test_ledger.csv` row 1 (`G2: PASS`).
- After `05`–`08`: run [`scripts/run_wp7_fusion.py`](../../../scripts/run_wp7_fusion.py) → `reports/wp7/` (exploratory `B0/M1/M2/C1/R1`, `calibration.json`).
- After `10`: assemble offline bundle via [`scripts/build_bundle.py`](../../../scripts/build_bundle.py) or `.\setup.ps1`.

---

### Phase 2 — Post-Hoc `vCDR` Site-Calibration Extension (`D25`)

*Prerequisite: run [`scripts/run_extension_cpu.py`](../../../scripts/run_extension_cpu.py) locally first to generate `reports/extension/draws_seed20261224.json` and `cpu_arms_summary.json`.*

| # | Folder / Script | Kaggle Kernel Slug | Accel | Pinned Commit | Inputs (`dataset` / `kernel`) | Primary Outputs & Role |
|---:|---|---|---|---|---|---|
| `11` | [`11_ext_vcdr_gpu/run_ext_gpu.py`](11_ext_vcdr_gpu/run_ext_gpu.py) | `glaucotrust-ext-vcdr-gpu` | `T4` | `f8f819c` | `papila-v2-private`, `01`, `03`, `04` | PAPILA `cup_threshold` (`500` draws) + `number_only_decoder` (`K=5`, `n=373` before `4.0 h` cap) |
| `12` | [`12_ext_holdout_bosch/run_holdout_bosch.py`](12_ext_holdout_bosch/run_holdout_bosch.py) | `glaucotrust-ext-holdout-bosch` | `T4` | `94241c3` | `01` | Leave-one-camera-out: train `Remidio+Forus`, eval `Bosch` (`n=145`) |
| `13` | [`13_ext_holdout_forus/run_holdout_forus.py`](13_ext_holdout_forus/run_holdout_forus.py) | `glaucotrust-ext-holdout-forus` | `T4` | `94241c3` | `01` | Leave-one-camera-out: train `Remidio+Bosch`, eval `Forus` (`n=126`) |

---

### Phase 3 — `v2, post-hoc` Classifier Recipe Experiment (Negative Result)

| # | Folder / Script | Kaggle Kernel Slug | Accel | Pinned Commit | Inputs (`dataset` / `kernel`) | Primary Outputs & Role |
|---:|---|---|---|---|---|---|
| `14` | [`14_v2_posthoc_screen/run_v2_screen.py`](14_v2_posthoc_screen/run_v2_screen.py) | `glaucotrust-v2-posthoc-screen` | `T4` | `41f3a50` | `papila-v2-private`, `03` | Inner-fold screening (`s11`, `R1/R2/R3` `o0–o4`, `R5` `o0–o2`; hit `5 h` session cap) |
| `15` | [`15_v2_screen_r5_tail/run_v2_screen_r5_tail.py`](15_v2_screen_r5_tail/run_v2_screen_r5_tail.py) | `glaucotrust-v2-screen-r5-tail` | `T4` | `41f3a50` | `papila-v2-private`, `03` | Finishes remaining `R5_convnext_tiny_448` inner folds `o3–o4` |
| `16` | [`16_v2_posthoc_final/run_v2_final.py`](16_v2_posthoc_final/run_v2_final.py) | `glaucotrust-v2-posthoc-final` | `T4` | `41f3a50` | `papila-v2-private`, `03` | Winner `R1_cosine` (`med_ep=8`), `3` seeds × `5` outer folds + unscored demo refit |

**Local CPU step after Phase 3:** run [`scripts/evaluate_outer.py`](../../../scripts/evaluate_outer.py) **once** on `outer_preds/` → `reports/v2/v2_outer_eval.json` + `reports/test_ledger.csv` row 2 (`0.468443` vs `B1` `0.502236`).

---

## Pushing a Runner
```bash
export KAGGLE_API_TOKEN=<your_token>
kaggle kernels push -p env/kaggle/runners/03_wp3_localizer_d21
```
