# GlaucoTrust: Controlled Evaluation of Test-Time-Augmentation vCDR Variability and Cross-Site Calibration for Three-Class Glaucoma Assessment

**Akshith Bharadwaj** *(Research Prototype Manuscript — IEEE Format Draft; Not a Clinical Diagnostic Device)*

---

## Abstract

*We evaluate whether test-time-augmentation (TTA) variability of the vertical cup-to-disc ratio (vCDR) improves three-class retinal fundus classification (healthy, glaucoma, glaucoma suspect) or selective referral over a point vCDR estimate and a patient-level shuffled control, under strict separation between external segmentation training (Chákṣu v2, CC BY 4.0) and target evaluation (PAPILA v2, 244 patients / 488 eyes). In a pre-registered nested cross-validation pipeline (5 outer folds × 4 inner folds × 3 split seeds; 135 classifier runs), a single-shot Chákṣu-trained disc localiser initially failed gate G1 (full-disc-in-crop mean 0.91701 vs 0.95 target) and passed after one disclosed PAPILA-informed augmentation retry (0.99385; 3 localisation failures). However, the Chákṣu-trained disc/cup segmenter failed zero-shot gate G3 on PAPILA v2 (disc Dice 0.89932, cup Dice 0.50728, vCDR MAE 0.19105, valid rate 0.99385; no retry performed per protocol D4), exhibiting a systematic +0.1820/+0.1854 upward vCDR shift while retaining r = 0.7755/0.7745 correlation. The visual baseline B1 passed gate G2 (macro-F1 0.502236, 95% CI [0.457421, 0.540779] vs majority class 0.270402), and temperature scaling reduced 10-bin ECE from 0.191853 to 0.054993 on seed 11. In exploratory fusion experiments, TTA vCDR spread (mean std 0.009302; q05–q95 coverage of the two-expert mean only 9/485 = 1.86%, or 11.55% after descriptive mean-bias removal) showed no correlation with vCDR error (Spearman ρ = −0.0269/−0.0381) or inter-expert disagreement (ρ = −0.0003), and M2 (macro-F1 0.524972) failed to improve over M1 (0.528238; paired Δ = −0.003163, 95% CI [−0.014869, +0.007535]) or beat the shuffled control C1 (p95 = 0.525239); calibrated max probability outperformed vCDR std for selective referral (AURC 0.262967 vs 0.365136). A pre-committed post-hoc classifier variant (`v2, post-hoc`, cosine LR `R1_cosine`) also underperformed B1 on outer test (0.468443 vs 0.502236, Δ = −0.033793). In a disclosed post-hoc calibration extension (D25), leave-one-camera-out hold-outs within Chákṣu (same grading panel) achieved near-zero zero-shot bias (−0.00231 Bosch; −0.00287 Forus) and cup Dice 0.90067–0.91838, consistent with grading-convention shift rather than camera hardware alone as a major contributor (confounded by site/population differences; not a controlled causal intervention); on PAPILA v2, frozen-segmenter linear scalar calibration reached vCDR MAE ≤ 0.10 in 98.8% of 500 draws at K = 20 patients (mean MAE 0.07783), outperforming an image-free local-mean baseline (MAE 0.12546, 0.0%), cup-threshold tuning (0.0%), and short number-only decoder tuning at K = 5 (15.28%, AUC drop).*

---

## I. Introduction

Glaucoma is a leading cause of irreversible blindness worldwide, projected to affect 111.8 million people aged 40–80 by 2040 [1]. Color fundus photography remains a widely accessible modality for inspecting the optic nerve head (ONH), where ophthalmologists assess the optic disc, optic cup, and vertical cup-to-disc ratio (vCDR). Automated black-box classifiers output probabilities without anatomical measurements, while anatomy-dependent pipelines degrade when optic disc or cup segmentation shifts across cameras, sites, or human grading conventions.

GlaucoTrust evaluates a reproducible three-class research prototype (**healthy**, **glaucoma**, **glaucoma suspect**) built around a single pre-registered question:

> *Do test-time-augmentation (TTA) spread features of vCDR improve three-class classification or selective risk beyond a single vCDR value and a shuffled-uncertainty control?*

All experiments preserve negative outcomes, strict patient grouping, and complete separation between external segmentation training (**Chákṣu v2**) and classification evaluation (**PAPILA v2**). Because PAPILA originates from a single clinical site and camera model (Topcon TRC-NW400) with only 68 suspect eyes, **no clinical utility or generalisation claim is supported**. We also make **no novel-algorithm claim**.

---

## II. Related Work

### A. Optic Disc/Cup Segmentation and Datasets
U-Net [2] and EfficientNet-B0 [3] remain widely used baselines for ONH segmentation and fundus classification. Public benchmarks differ in licence clarity, camera hardware, and annotation design. **PAPILA v2** [4], [5] provides 488 paired OD/OS photographs from 244 patients (333 healthy, 87 glaucoma, 68 suspect) with two experts' contour annotations. **Chákṣu v2** [6] (`CC BY 4.0`, DOI `10.6084/m9.figshare.20123135.v2`) provides 1,345 multi-camera images (`Bosch` 145, `Forus` 126, `Remidio` 1,074) with five experts' masks and precomputed `STAPLE` consensus masks. Earlier project plans considered `REFUGE1` [7], `REFUGE2` [8], and `G1020` [9]; `REFUGE1` was superseded by `Chákṣu v2` (`D20`) because `REFUGE1` publication requires email approval, `REFUGE2` was excluded to avoid camera overlap with PAPILA, and `G1020` lacked a verifiable licence. In our post-hoc extension, `Drishti-GS` was unreachable at its official host (`cvit.iiit.ac.in`, DNS failure on two attempts, 2026-12-24), and `RIM-ONE DL` [10] was excluded because its official README forbids adding external databases to train or tune.

### B. Segmentation Uncertainty in Glaucoma Diagnosis
The closest prior study is **Wundram et al. (MIDL 2024)** [11], which compares deterministic U-Net, Probabilistic U-Net [12], PHiSeg [13], MC Dropout [14], and ensembles (10 seeds, 11 experts) to propagate segmentation uncertainty into binary (*suspect* vs *not suspect*) glaucoma classification on Chákṣu. In their Table 1, probabilistic segmentation improved 72-bin Rim Thickness Curve AUROC (0.857 → 0.899), **but not CDR-only AUROC** (deterministic U-Net 0.888 vs Probabilistic U-Net 0.869, PHiSeg 0.882, MC Dropout 0.887, 10-seed ensemble 0.886). Unlike Wundram et al., GlaucoTrust enforces strict external-only segmenter training, three-class evaluation, nested patient-grouped CV across 3 seeds, 2,000 patient-level bootstrap resamples, temperature scaling [15], selective referral (AURC [16]), Grad-CAM [17], and a paired-eye shuffled-uncertainty control (`C1`).

### C. Scalar Weak Supervision and Constrained Adaptation
For the post-hoc extension (Section V), differentiable scalar-constraint penalties were introduced by **Kervadec et al. (2019)** [18] and extended to constrained / source-relaxed domain adaptation without target masks by **Bateson et al. (2020, 2021)** [19], [20]. Differentiable vCDR estimation layers using scalar vCDR as weak supervision for OD/OC segmentation were introduced by **Meng et al. (2023, 2024)** [21], [22]. We credit these methods explicitly and claim no algorithmic novelty.

---

## III. Methodology

### A. Data Governance, Splits, and Duplicate Screen
- **PAPILA v2** (`PAPILA.zip`, SHA-256 `15B053DF...2A7D`, academic use under GPL 3.0 confirmed by project owner): canonical `class_order = ["healthy", "glaucoma", "suspect"]` (`0, 1, 2`). Raw contour duplicates (`11` `" 2.txt"` LF/CRLF copies) were ignored without altering raw files (`D16`).
- **Automated duplicate screening (`D19` deviation — NOT human review):** Exact SHA-256 found 0 duplicates; 64-bit `pHash` (`Hamming ≤ 6`) returned 308 cross-patient pairs driven by circular camera borders. An approved automated SIFT/RANSAC green-channel vessel screen (locked on 150 positive vs 200 negative controls, threshold `7` inliers) flagged `0/308` pairs (`max = 4`).
- **Splits (`D18`):** 5 outer folds × 4 inner folds (`StratifiedGroupKFold` grouped by `patient_id`, seeds `11, 22, 33`) generated with `scikit-learn 1.9.1` (avoiding PR #32540 in `1.6.1`), locked at `fold_hash = 237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95`.
- **Chákṣu v2 Option A split (`D20`):** Pooled 1,345 `STAPLE` image/mask pairs stratified 85/15 by camera (`seed = 42`, known `Bosch` `P<n>` pairs grouped; 1,285 rows lack patient IDs and are split image-level), locked at `split_hash = 9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127`. **Zero PAPILA paths enter localiser or segmenter training (`D4`).**

### B. Models, TTA, Fusion, Calibration, and Evaluation Rules
- **Localiser (WP3) & Segmenter (WP5):** `smp.Unet` (`efficientnet-b0`, `imagenet`), `512×512`, `0.5·soft_Dice + 0.5·BCE`, AdamW (`lr = 3e-4`, `wd = 1e-4`), batch 8, max 100 epochs, patience 15. Localiser crops use `3×` max disc bounding-box side (failure if no disc component `≥ 0.1%`).
- **Classifier `B1` (WP4):** `timm` `efficientnet_b0`, `384×384` localiser crops, FP32, balanced cross-entropy `N/(3n_c)`, 5 head-only epochs (`1e-3`) + up to 40 unfrozen epochs (patience 8, `lr ∈ {1e-4, 3e-5}`), `135` total runs (`5×3×(2×4+1)`).
- **TTA (WP6):** `K = 16` (`hflip × {-10,-5,5,10}° × gamma {0.9,1.1}`), bilinear inverse warping of continuous probability maps, threshold `0.5`, LCC, validity (`outside ≤ 0.05`, no crop-border touch), inclusive vertical extent, `ddof=0` std, linear `q05/q95`, `null` if `valid_rate < 0.80`.
- **Fusion & controls (WP7):** Standardised balanced L2 logistic regression (`C ∈ {0.01,0.1,1,10}` by inner log-loss) on inner-OOF visual logits only: `B0` (point vCDR), `B1` (visual), `M1` (`B1`+mean vCDR), `M2` (`M1`+spread/valid_rate), `C1` (20 patient-level paired-eye permutations), `R1` (80%-coverage referral: calibrated max-prob vs `vCDR std`). Bounded temperature scaling (`T ∈ [0.05, 10.0]`) minimizes inner-OOF NLL (`D13`).
- **Unified rejection accounting (`D9`):** Unlocalised/rejected eyes enter `"rejected_no_pred"` as false negatives in all-eye denominators, receive confidence `0.0` in tie-averaged AURC, and are excluded from ECE/Brier/AUC with `n_excluded_no_probs` reported. Outer-test scoring runs **once** via `scripts/evaluate_outer.py` (append-only `reports/test_ledger.csv`).

---

## IV. Main Study Results

### A. Disc Localisation (`WP3`, Gate `G1`)
- **Run v1 (baseline `flip_only`, `glaucotrust-wp3-localizer-g1` v1, commit `d588c4c`):** Chákṣu val Dice `0.97686`, PAPILA full-disc-in-crop mean **`0.91701`** (`24` loc failures, `17/16` crop-missed-GT) → **`G1: FAIL`**.
- **Run D21 (single disclosed PAPILA-informed augmentation retry, `glaucotrust-wp3-localizer-g1-d21` v1, commit `313cf02`):** Fixed geometric/photometric recipe; Chákṣu val Dice `0.97739`, PAPILA full-disc-in-crop mean **`0.99385`** (`485/488` for both `exp1` and `exp2`; `3` failures: `RET055OD`, `RET093OD`, `RET268OD`; mean disc Dice `0.90618`) → **`G1: PASS / APPROVED` (`D22`)**.

### B. Zero-Shot Disc/Cup Segmentation (`WP5`, Gate `G3: FAIL`)
Trained strictly on Chákṣu v2 (`glaucotrust-wp5-segmenter-s0` v1, `best_epoch = 64/79`, `1.552 h`, `papila_paths = 0`): in-domain Chákṣu val reached disc Dice **`0.97621`**, cup Dice **`0.92058`**. Zero-shot on PAPILA v2 (`n = 488`):

| Criterion | Target | `exp1` | `exp2` | Mean / Actual | Status |
|---|---|---:|---:|---:|:---:|
| Disc Dice | `≥ 0.90` | `0.92029` | `0.87836` | **`0.89932`** | **FAIL** |
| Cup Dice | `≥ 0.75` | `0.52030` | `0.49426` | **`0.50728`** | **FAIL** |
| vCDR MAE | `≤ 0.10` | `0.18973` | `0.19237` | **`0.19105`** | **FAIL** |
| Valid rate | `≥ 0.90` | — | — | **`0.99385`** (`485/488`) | **PASS** |

Predicted vCDR averaged `0.5488` vs GT `0.3668` (`exp1`) / `0.3634` (`exp2`), a **`+0.1820 / +0.1854` systematic upward bias** on `95.1% / 95.5%` of eyes, while Pearson correlation stayed `r = 0.7755 / 0.7745` (inter-expert MAE `0.0363`, bias `+0.0035`, `r = 0.9536`). Per `D4` and `D23`, **no retry was performed**, `G3 = FAIL` was accepted, anatomy was reported **negative**, and `M1`/`M2` were labelled **exploratory**.

### C. Visual Baseline `B1` (`WP4`, `135/135` Runs, Gate `G2: PASS`)
Executed across private Kaggle T4 kernels `s11` (`1.5377 h`), `s22` (`1.6456 h`), and `s33` (`1.5962 h`; pinned commit `4ef1cf5`). Single authorized outer-test evaluation (`reports/test_ledger.csv`, row 1) yielded **`B1` mean macro-F1 = `0.502236`** (95% patient-level bootstrap CI `[0.457421, 0.540779]`) > majority-class baseline `0.270402` → **`G2: PASS / APPROVED` (`D24`)**. Balanced accuracy was `0.494237`, suspect recall `0.210784` (CI `[0.139640, 0.286328]`), all-eye accuracy `0.669399`, uncalibrated AURC `0.214628`, Brier `0.532302`, ECE-10 `0.206793` (`n_excl = 3`). `D10` numerical reproducibility rerun (`s11_o0_refit`) measured `max_abs_logit_diff = 0.001336` (`mean = 0.000522`).

In a separate pre-committed **`v2, post-hoc`** experiment (`docs/V2_RECIPE.md`, commit `1760d06`, `6.90 h` GPU total), six recipes (cosine LR, stronger augmentation, `448×448`, horizontal-flip TTA, `convnext_tiny`, and an ensemble) were screened strictly on seed `11` inner folds. Cosine-LR EfficientNet-B0 (`R1_cosine`, `384`, standard aug, no TTA) won inner screening (`0.526291`, median best epoch `8`), but underperformed `B1` on the single outer-test evaluation (`reports/test_ledger.csv`, row 2): **`macro-F1 = 0.468443`** (95% CI `[0.422775, 0.510730]`, **`Δ = −0.033793`** vs `B1`, balanced accuracy `0.464748`, AURC `0.247753`, Brier `0.563091`, ECE-10 `0.215808`). **`B1` remains the shipped offline model.**

### D. TTA Uncertainty Validity (`WP6`), Fusion (`WP7`, `G4`), & Referral (`R1`)
On `485/488` available eyes (`features_hash = 88F5534A...12E15`), `vcdr_std` (`mean = 0.009302`, `median = 0.007990`) failed to track vCDR error (`exp1`: Spearman `ρ = −0.0269`, AUROC `0.4502`; `exp2`: `ρ = −0.0381`, AUROC `0.4342`) or inter-expert disagreement (`ρ = −0.0003`, `p = 0.9943`). The TTA `q05–q95` interval (`mean width = 0.027497`, `median = 0.023379`) covered the two-expert mean vCDR on only **`9/485` eyes (`1.86%`)** (`exp1`: `1.03%`; `exp2`: `1.65%`); even after descriptively subtracting the global in-sample mean bias (`+0.18254`), coverage was only **`56/485` (`11.55%`)** vs a nominal `90%` interval (`reports/wp6/tta_q05_q95_coverage.json`).

| Model (mean across `s11,s22,s33`) | Macro-F1 (95% CI) | Suspect Rec | AURC | ECE-10 | Brier |
|---|---:|---:|---:|---:|---:|
| `B1` (shipped, raw) | `0.5022` (`[0.4574, 0.5408]`) | `0.2108` | `0.2146` | `0.2068` | `0.5323` |
| `B0` (point vCDR, expl.) | `0.5095` (`[0.4570, 0.5603]`) | `0.2843` | `0.2367` | `0.0948` | `0.5273` |
| `M1` (`B1`+vCDR, expl.) | `0.5282` (`[0.4840, 0.5695]`) | `0.3529` | `0.2649` | `0.0749` | `0.5150` |
| `M2` (`M1`+spread, expl.) | `0.5250` (`[0.4788, 0.5673]`) | `0.3284` | `0.2630` | `0.0675` | `0.5140` |
| `C1` (20-perm shuffle) | `0.5137` (`p95 = 0.5252`) | — | `0.2764` | — | — |

All three `G4` criteria failed: `G3` failed, paired **`M2 − M1 = −0.003163`** (95% CI `[−0.014869, +0.007535]`, crosses zero), and `M2` (`0.524972`) < `C1 p95` (`0.525239`). In **`R1`** (80% coverage, exploratory `M2`), calibrated max probability strongly outperformed `vCDR std` (**AURC `0.262967` vs `0.365136`**; accuracy `0.6761` vs `0.6453`).

### E. Calibration & `R2` Robustness (`WP8`)
Applying the inner-OOF median temperature **`T = 3.32148`** to `B1` (`s11` clean outer test) reduced 10-bin ECE from `0.191853` to **`0.054993`** (`−71.3%`) and Brier from `0.519462` to **`0.455979`** (`macro-F1 = 0.516331` unchanged). Under raw-image `R2` corruptions (`glaucotrust-wp8-r2-wp9-demo`), the quality gate flagged `100%` of Gaussian blur (`σ = 1, 2, 4`), `44–46%` of extreme brightness (`0.6, 1.4`), `44%` of low contrast (`0.6`), and `57%` of `jpeg_q30`. Performance dropped most under `blur_sigma_4` (`macro-F1 0.3530`, `AURC 0.5041`) and `jpeg_q30` (`macro-F1 0.3936`, `6` loc failures). Grad-CAM on `conv_head` was verified (`139,587 B` PNG).

---

## V. Post-Hoc Extension: How Many `vCDR` Values Make a Chákṣu-Trained Model Usable?

*Explicitly post-hoc and PAPILA-informed (`docs/EXTENSION.md`, frozen at `88cf104`/`ffa71b1`; decision `D25`: frozen segmenter plus scalar calibration layer is primary; decoder and mask tuning are comparisons only); main-study `G3 = FAIL` remains unchanged. Success rule: `vCDR MAE ≤ 0.10` in `≥ 97.5%` of draws.*

### A. Cross-Site Grading Shift vs Within-Dataset Camera Shift
Chákṣu leave-one-camera-out hold-outs trained strictly without the target camera (`glaucotrust-ext-holdout-bosch`, `glaucotrust-ext-holdout-forus`) preserved near-zero bias and high cup Dice zero-shot:
- **Target `Bosch` (`n = 145`):** zero-shot `vCDR MAE = 0.03213`, **`bias = −0.00231`**, `cup Dice = 0.91838`, `disc Dice = 0.97867`, `valid = 1.0`.
- **Target `Forus` (`n = 126`):** zero-shot `vCDR MAE = 0.03937`, **`bias = −0.00287`**, `cup Dice = 0.90067`, `disc Dice = 0.97652`, `valid = 1.0`.
- **Target `PAPILA v2` (`n = 485`):** zero-shot `vCDR MAE = 0.19105`, **`bias = +0.1820 / +0.1854`**, `cup Dice = 0.50728`, `disc Dice = 0.89932`.

These observations are **consistent with** grading-convention shift (rather than camera hardware alone) as a major contributor to `G3: FAIL`; however, because site, patient population, and grading panel vary together, this observational contrast does not establish causality.

### B. Adaptation Curves on PAPILA v2 (`K` Patients, 500 Draws)
| Arm | `K = 5` (MAE / `%≤0.10`) | `K = 10` | `K = 20` | `K = 50` | Cup Dice | G-vs-H AUC |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot (`K=0`) | `0.19105` / `0.0%` | — | — | — | `0.50728` | `0.83828` |
| Local mean (img-free) | `0.13246` / `0.0%` | `0.12830` / `0.0%` | `0.12546` / `0.0%` | `0.12402` / `0.0%` | — | `0.50000` |
| **Offset** (`D25`) | `0.09501` / `81.0%` | `0.09214` / `92.0%` | `0.09039` / `97.4%` | **`0.08927` / `100.0%`** | `0.50728`* | `0.83890` |
| **Linear** (`D25` primary) | `0.08587` / `88.6%` | `0.08051` / `96.2%` | **`0.07783` / `98.8%`** | **`0.07574` / `100.0%`** | `0.50728`* | `0.83869` |
| Cup threshold (GPU) | `0.16502` / `0.0%` | `0.16478` / `0.0%` | `0.16462` / `0.0%` | `0.16470` / `0.0%` | `0.54502` | `0.82848` |
| Number-only decoder (GPU) | `0.11429` / `15.28%` (`n=373`†) | `NOT RUN`† | `NOT RUN`† | `NOT RUN`† | `0.54487` | `0.80328` |

*\*Scalar-only calibration leaves masks unchanged. †`glaucotrust-ext-vcdr-gpu` hit its 4.0 h wall-clock cap at `draw 373` of `K=5`; `K=10,20,50` and `mask_finetune` did not run.*

On PAPILA v2, **simple linear scalar calibration passed the 97.5% reliability criterion at `K = 20` patients (`98.8% ≤ 0.10`, mean MAE `0.07783`)**, whereas `offset` required `K = 50` (`100%`), `cup_threshold` saturated at `τ = 0.99` (`0.0%` pass), and short `K=5` number-only decoder tuning degraded both disc Dice (`0.9049 → 0.8803`) and glaucoma-vs-healthy AUC (`0.8386 → 0.8033`). On the already-unbiased Chákṣu hold-outs, every arm passed `≥ 97.5%` at all tested `K` (including `K=0`), and small-`K` calibration slightly *increased* MAE due to sampling variance.

---

## VI. Limitations and Conclusion

Limitations include single-site, single-camera classification data (`PAPILA v2`), small suspect class (`n = 68`), automated rather than human duplicate screening (`D19`), missing patient IDs for 1,285 Chákṣu images, wall-clock caps leaving `K ≥ 10` GPU number-only decoder and PAPILA mask-finetune arms unrun, and an unweighted demo refit script bug disclosed in `reports/WP9.md` (main CV unaffected). **No clinical or generalisation claim is made.** Consistent with Wundram et al. [11], TTA vCDR spread did not improve glaucoma classification over a point vCDR estimate or calibrated visual baseline (`G4` neutral/negative). Consequently, the shipped GlaucoTrust prototype deploys the temperature-scaled visual baseline **`B1`** with quality gating, referral, and `conv_head` Grad-CAM attribution.

---

## References

All links verified during project auditing (2026-12-22 to 2026-12-26).

[1] Y.-C. Tham et al., "Global prevalence of glaucoma and projections of glaucoma burden through 2040," *Ophthalmology*, 121(11):2081–2090, 2014. https://pubmed.ncbi.nlm.nih.gov/24974815/  
[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," *arXiv:1505.04597*, 2015. https://arxiv.org/abs/1505.04597  
[3] M. Tan and Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," *arXiv:1905.11946*, 2019. https://arxiv.org/abs/1905.11946  
[4] O. Kovalyk et al., "PAPILA: Dataset with fundus images and clinical data of both eyes of the same patient for glaucoma assessment," *Scientific Data*, 9:291, 2022. https://doi.org/10.1038/s41597-022-01388-1  
[5] PAPILA Dataset v2, Figshare DOI `10.6084/m9.figshare.14798004.v2`, 2022. https://api.figshare.com/v2/articles/14798004/versions/2  
[6] J. R. H. Kumar et al., "Chákṣu: A glaucoma specific fundus image database," *Scientific Data*, 10:70, 2023. https://doi.org/10.1038/s41597-023-01943-4  
[7] J. I. Orlando et al., "REFUGE Challenge," *Medical Image Analysis*, 59:101570, 2020. https://arxiv.org/abs/1910.03667  
[8] H. Fang et al., "REFUGE2 Challenge," *arXiv:2202.08994*, 2022. https://arxiv.org/abs/2202.08994  
[9] M. N. Bajwa et al., "G1020: A Benchmark Retinal Fundus Image Dataset," *arXiv:2006.09158*, 2020. https://arxiv.org/abs/2006.09158  
[10] F. J. Fumero Batista et al., "RIM-ONE DL: A Unified Retinal Image Database for Assessing Glaucoma Using Deep Learning," *Image Analysis & Stereology*, 39(3):161–167, 2020. https://github.com/miag-ull/rim-one-dl  
[11] A. M. Wundram et al., "Leveraging Probabilistic Segmentation Models for Improved Glaucoma Diagnosis: A Clinical Pipeline Approach," *PMLR (MIDL)*, 250:1725–1740, 2024. https://proceedings.mlr.press/v250/wundram24a.html  
[12] S. A. A. Kohl et al., "A Probabilistic U-Net for Segmentation of Ambiguous Images," *arXiv:1806.05034*, 2018. https://arxiv.org/abs/1806.05034  
[13] C. F. Baumgartner et al., "PHiSeg: Capturing Uncertainty in Medical Image Segmentation," *arXiv:1906.04045*, 2019. https://arxiv.org/abs/1906.04045  
[14] Y. Gal and Z. Ghahramani, "Dropout as a Bayesian Approximation," *arXiv:1506.02142*, 2015. https://arxiv.org/abs/1506.02142  
[15] C. Guo et al., "On Calibration of Modern Neural Networks," *arXiv:1706.04599*, 2017. https://arxiv.org/abs/1706.04599  
[16] Y. Geifman and R. El-Yaniv, "Selective Classification for Deep Neural Networks," *arXiv:1705.08500*, 2017. https://arxiv.org/abs/1705.08500  
[17] R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *arXiv:1610.02391*, 2016. https://arxiv.org/abs/1610.02391  
[18] H. Kervadec et al., "Constrained-CNN losses for weakly supervised segmentation," *Medical Image Analysis*, 54:88–99, 2019. https://doi.org/10.1016/j.media.2019.02.009  
[19] M. Bateson et al., "Source-Relaxed Domain Adaptation for Image Segmentation," *MICCAI 2020*. https://arxiv.org/abs/2005.03697  
[20] M. Bateson et al., "Constrained Domain Adaptation for Image Segmentation," *IEEE TMI*, 40(7):1875–1887, 2021. https://doi.org/10.1109/TMI.2021.3067688  
[21] Y. Meng et al., "Dual Consistency Enabled Weakly and Semi-Supervised Optic Disc and Cup Segmentation With Dual Adaptive Graph Convolutional Networks," *IEEE TMI*, 42(2):416–429, 2023. https://doi.org/10.1109/TMI.2022.3203318  
[22] Y. Meng et al., "Multi-granularity learning of explicit geometric constraint and contrast for label-efficient medical image segmentation and differentiable clinical function assessment," *Medical Image Analysis*, 95:103183, 2024. https://doi.org/10.1016/j.media.2024.103183  
