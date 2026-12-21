# GlaucoTrust — Prior-Art Review: Wundram et al. (MIDL 2024)

- **Date reviewed:** `2026-12-21`
- **Paper:** Anna M. Wundram, Paul Fischer, Stephan Wunderlich, Hanna Faber, Lisa M. Koch, Philipp Berens, and Christian F. Baumgartner. *"Leveraging Probabilistic Segmentation Models for Improved Glaucoma Diagnosis: A Clinical Pipeline Approach."* **PMLR 250:1725–1740, 2024 (MIDL 2024 – Full Paper Track)**, © 2024 CC-BY 4.0.
- **Official landing page:** `https://proceedings.mlr.press/v250/wundram24a.html`
- **Full PDF reviewed (all 16 pages, pp. 1725–1740):** `https://raw.githubusercontent.com/mlresearch/v250/main/assets/wundram24a/wundram24a.pdf`
- **Public code reviewed:** `https://github.com/annawundram/glaucoma-diagnosis-pipeline` (`main` branch; **no `LICENSE` file present** in GitHub API metadata).
- **Novelty disclaimer:** **No novelty claim is made in this report.** Per Master Plan §1, GlaucoTrust acknowledges that Wundram et al. (2024) already propagate optic disc/cup segmentation uncertainty into downstream glaucoma classification.

---

## 1. Summary of Wundram et al. (2024)

### Methodology (PDF pp. 3–5, pp. 1727–1729, §2)
Five-stage clinical pipeline (Fig. 1, PDF p. 3 / p. 1727):
1. **ROI extraction (§2.1, PDF p. 4 / p. 1728):** Deterministic 7-level U-Net (Kohl et al., 2018 architecture; bilinear upsampling, no transposed convolutions) predicts cup & disc on full-view fundus images; padded quadratic bounding box cropped and resized to `320 × 320` px.
2. **Probabilistic OD/OC segmentation (§2.2, PDF pp. 4–5 / pp. 1728–1729):** Approximates $p(s|x)$ and draws samples $s_i$ using four methods compared against a deterministic U-Net:
   - **Probabilistic U-Net** (Kohl et al., 2018; `zdim=6`, `beta=1.0`, aleatoric)
   - **PHiSeg** (Baumgartner et al., 2019; `total_levels=7`, `latent_levels=5`, `zdim=2`, `beta=1.0`, aleatoric)
   - **MC Dropout** (rate `0.2` on all layers except final four segmentation layers; epistemic)
   - **Ensembles:** `Ensemble_seeds` (10 U-Nets, different seeds) and `Ensemble_experts` (11 U-Nets, one per expert annotator across Chákṣu + RIGA; epistemic)
   - Trained with combined Chákṣu + RIGA, **randomly sampling one expert annotation per batch** (Appendix A, PDF p. 13 / p. 1737; confirmed in `load_data.py:77,123`). **No augmentation** used for segmentation networks (Appendix A, p. 1737).
   - Model selection: Dice on val for U-Net/ensembles; **Generalized Energy Distance (GED)** on val for Prob. U-Net, PHiSeg, MC Dropout (Appendix A, p. 1737; `phiseg_pytorch/train.py:73-87`).
3. **Rim Thickness Curve (RTC) extraction (§2.3, PDF p. 5 / p. 1729; Fig. 5, PDF p. 15 / p. 1739):** Deterministic $g: s_i \mapsto r_i$. Rotates a beam centered at the optic cup $360^\circ$ at $0.5^\circ$ increments, computing Euclidean distance between cup and disc borders → `720`-element vector per sample (averaged into `72` bins of 10 in classification to prevent overfitting; §2.4, p. 1729; `classification_evaluation_rtc.py:65-66`).
4. **Classification (§2.4, PDF p. 5 / p. 1729):** Scikit-learn `LogisticRegression` (`max_iter=4000`) predicting **binary** `"glaucoma suspect"` vs `"not glaucoma suspect"` from each sample's 72-bin RTC (or scalar CDR baseline). Threshold tuned by **Youden index** on validation set.
5. **Marginalization (§2.5, PDF p. 5 / p. 1729):**
   $$p(d|x) = \int p(s|x)\, f(g(s))\, ds \approx \frac{1}{N}\sum_{i=1}^{N} f(g(s_i))$$
   with $N=100$ for Prob. U-Net / PHiSeg / MC Dropout, $N=10$ for `Ensemble_seeds`, $N=11$ for `Ensemble_experts`.

### Datasets & Splits (§3.1, PDF pp. 5–6 / pp. 1729–1730)
- **Chákṣu** (Kumar et al., 2023): `1,345` fundus images (`807` train / `202` val / `336` official test — confirmed in `classification_evaluation_cdr.py:63-71`), `5` expert OD/OC masks + STAPLE consensus + `5` binary expert diagnosis votes (`majority_vote`).
- **RIGA** (Almazroa et al., 2018): `750` fundus images, `6` expert OD/OC masks, **no diagnosis labels** (segmentation training only, 80/20 split).
- Note: **Chákṣu images & masks ARE used to train the segmenter** (same dataset used for classification test split), whereas GlaucoTrust forbids PAPILA from segmenter/localiser training (§2 Rule 4).

### Headline Quantitative Results (Table 1, PDF p. 6 / p. 1730)

| Segm. Source | RTC AUROC | CDR AUROC | RTC Sens | CDR Sens | RTC Spec | CDR Spec | Dice | Pearson CC vs Expert Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Det. U-Net | 0.857 | 0.888¹ | 0.701 | 0.771 | 0.838 | 0.845 | 0.919 | — |
| `Ensemble_experts` | 0.863 | 0.890 | 0.719 | 0.789 | 0.802 | 0.853 | 0.907 | 0.629 |
| `Ensemble_seeds` | **0.899** | 0.886 | 0.824 | 0.736 | 0.792 | 0.888 | **0.926** | 0.639 |
| Prob. U-Net | 0.876 | 0.869 | 0.877 | 0.824 | 0.749 | 0.799 | 0.871 | 0.612 |
| PHiSeg | 0.884 | 0.882 | 0.807 | 0.842 | 0.741 | 0.752 | 0.900 | **0.653** |
| MC Dropout | 0.885 | 0.887 | 0.736 | 0.736 | 0.835 | 0.874 | 0.894 | 0.592 |
| Expert Annotations | 0.957 | 0.930 | 0.921 | 0.883 | 0.884 | 0.866 | — | — |
| ResNet50 (black box) | 0.884 | — | 0.754 | — | 0.853 | — | — | — |

*(Note: Table 1 prints `0.8881` for Det. U-Net CDR AUROC — likely a footnote marker or typo for `0.888`.)*

### Authors' Key Findings & Stated Limitations (§3.3–§4, PDF pp. 6–8 / pp. 1730–1732)
- Probabilistic segmentation methods improved RTC AUROC over deterministic U-Net (`0.857` → up to `0.899`), **however** notice **for CDR alone, deterministic U-Net (`0.888`) actually matched or beat every probabilistic method except `Ensemble_experts` (`0.890`)!** (An important nuance directly relevant to GlaucoTrust's vCDR-only research question!)
- `Ensemble_seeds` gave the best RTC AUROC (`0.899`), while `PHiSeg` gave the best qualitative entropy maps and Pearson correlation (`CC = 0.653`) with mean expert prediction.
- Stated limitation (§4, p. 1732): *"A limitation of our work is the sole focus on rim thickness as diagnostic feature."* Future work mentions optic cup color/intensity and laterality (OD/OS).
- Additional unstated limitations observed on reading the paper & code:
  - No confidence intervals, bootstrap tests, or significance tests in Table 1.
  - No shuffled-uncertainty or null control experiment.
  - No calibration evaluation (ECE, Brier, temperature scaling); §3.3 (p. 1731) explicitly notes calibration as future work.
  - No selective prediction / referral / risk-coverage curve.
  - No robustness / image-corruption test.
  - No explicit patient-level grouping verification mentioned for Chákṣu or RIGA splits.
  - Only binary classification (`suspect` vs `not suspect`), not 3-class (`normal` / `suspect` / `glaucoma`).
  - No explainability visualization for black-box visual features (ResNet50 is a standalone baseline, not fused with anatomy).

---

## 2. Discrepancies Found by Inspecting the Public Code Repository

Inspecting `https://github.com/annawundram/glaucoma-diagnosis-pipeline` revealed concrete paper-vs-code differences:

1. **Decision threshold discrepancy:** Paper §2.5 (p. 1729) states *"thresholding the above probability at 0.5"*, while §2.4 (p. 1729) & Appendix A (p. 1737) specify Youden index on validation. The actual scripts (`classification_evaluation_cdr.py:178-188,235`, `classification_evaluation_rtc.py:185-194,241`) search a coarse Youden grid (`[0.05, 0.1, 0.15, 0.2]` for CDR; `[0.05, 0.1, 0.15, 0.2, 0.25, 0.3]` for RTC) and apply `best_threshold` to the mean predicted probability.
2. **Area CDR vs Vertical CDR discrepancy:** Paper §3.3 (p. 1731) says *"we additionally extracted the area CDR from all segmentations"*. While `phiseg_dataset.py:194-224` computes `"area_cdr"`, `classification_evaluation_cdr.py:58-128` reads `"vertical_CDR"` from the H5 files.
3. **Bug in `dice_evaluation.py:42`:** `dice_coef_ds` appends per-image Dice to `dice_list` but executes `return np.mean(dice)` (returning only the last image's Dice scalar instead of `np.mean(dice_list)`).
4. **Input preprocessing:** `load_data.py:62,107` uses **per-image** z-score normalization `(image - image.mean()) / image.std()`, not ImageNet statistics.
5. **No repository licence:** GitHub API returns empty `license` field — do not copy code directly into GlaucoTrust.
6. **Silent exception handling in `phiseg_dataset.py:225-229`:** Invalid contours fall into bare `except:` saving `PhiSeg_weird_array...` while leaving zero-initialized `rim_thickness_h5` entries (contrast with GlaucoTrust's explicit `valid_rate` / `null` rule).
7. **ResNet50 baseline** is in a separate repo referenced in `README.md:34` (`baumgach/chaksu-classifier`).

---

## 3. Side-by-Side Comparison: Wundram et al. (2024) vs GlaucoTrust Master Plan

| Dimension | Wundram et al. (MIDL 2024) | GlaucoTrust (Master Plan, 03 Dec 2026) | Relationship |
|---|---|---|---|
| **Research objective** | Show probabilistic segmentation uncertainty propagated via RTC marginalization improves interpretable binary glaucoma screening vs deterministic U-Net (§1, p. 1727) | Test whether TTA vCDR spread features (`std, q05, q95, valid_rate`) improve 3-class classification or selective risk beyond single/mean vCDR and a shuffled-uncertainty control (§1) | **Related; distinct hypothesis & task** |
| **Task / classes** | **Binary:** `glaucoma suspect` vs `not glaucoma suspect` (majority vote of 5 experts; §2.4, §3.1) | **3-class:** `Healthy (0)`, `Glaucoma (1)`, `Suspect (2)` (PAPILA clinical diagnosis; §1, §4) | **Different** |
| **Datasets & domain separation** | Chákṣu (seg train + cls train/val/test) + RIGA (seg train/val). **Same target dataset trains segmenter & evaluates classifier** (§3.1–3.2) | **Strict separation:** REFUGE + G1020 train localiser/segmenter; **PAPILA never trains/tunes localiser/segmenter** (§2 Rule 4, §4) | **Different (stricter domain shift)** |
| **ROI / localiser** | 7-level U-Net (cup+disc) → padded quadratic bbox → `320×320` (§2.1, p. 1728) | EfficientNet-B0 U-Net (disc only) → `3×` larger disc bbox, letterboxed `512×512`; fail if component `< 0.1%` (§5.1) | **Similar two-stage idea, different architecture & failure rule** |
| **Segmentation architecture** | Custom 7-level U-Net / Prob. U-Net / PHiSeg / MC-Dropout U-Net, trained from scratch, per-image norm, multi-annotator random draw (§2.2, `load_data.py`) | Deterministic `smp` U-Net with ImageNet EfficientNet-B0 encoder, 2 sigmoid channels, Dice+BCE, `512×512` (§5.1) | **Different** |
| **Uncertainty estimation** | **Model-level / multi-annotator:** Prob. U-Net, PHiSeg (aleatoric), MC Dropout, 10-seed / 11-expert ensembles (epistemic), $N=100$ (or 10/11) samples (§2.2, §2.5) | **Input-perturbation TTA:** $K=16$ (flip × 4 rotations × 2 gammas) on one deterministic U-Net (§5.2) | **Different mechanism** |
| **Anatomy representation** | **RTC** (`720` → `72` binned means) + CDR baseline (`vertical_CDR` in code / `area CDR` in paper text) (§2.3, §3.3) | **vCDR only** (`vertical_extent(cup) / vertical_extent(disc)`) with strict validity checks & summary stats (`mean, std, q05, q95, valid_rate`; `null` if `< 0.80`) (§5.2) | **Different (narrower anatomy feature)** |
| **Classification model** | Scikit-learn `LogisticRegression` on RTC/CDR only; standalone ResNet50 black-box baseline (§2.4, §3.3) | `timm` `efficientnet_b0` visual classifier (`384×384`) **+ late-fusion L2 logistic regression** combining 3 visual logits + vCDR features (§5.1, §5.3) | **Different (multimodal fusion vs pure anatomy)** |
| **Uncertainty propagation / fusion** | **Monte Carlo marginalization** over classifier outputs $p(d|x) \approx \frac{1}{N}\sum f(g(s_i))$ (§2.5, p. 1729) | **Feature-level late fusion** of summary statistics (`std, q05, q95, valid_rate`) with visual logits, visual-only fallback (§5.3) | **Different** |
| **Evaluation & statistics** | Single train/val/test split; AUROC, sensitivity, specificity (Youden), Dice, Pearson CC vs expert mean. **No CIs, no bootstrap, no patient-grouping check noted** (Table 1, p. 1730) | Nested 5×4 patient-grouped CV across 3 split seeds (or 2 per compute rule), **2,000 patient-level bootstrap resamples**, macro-F1 primary, suspect recall, AURC, ECE, Brier, Dice, IoU, vCDR MAE, Spearman/AUROC vs error (§6) | **Different (more rigorous validation/stats)** |
| **Experimental controls** | Deterministic U-Net, Expert Annotations upper bound, ResNet50 black-box baseline (§3.3) | **B0** (vCDR only), **B1** (visual only), **M1** (+vCDR), **M2** (+uncertainty), **C1** (20-perm shuffled-uncertainty control across patients), **R1** (referral prob vs std), **R2** (corruption suite) (§6) | **GlaucoTrust adds C1 negative control, R1, R2** |
| **Calibration, referral & explainability** | **Not performed** (calibration noted as future work, §3.3 p. 1731; entropy maps & polar RTC plots shown qualitatively, Fig. 3 p. 1732) | Per-path temperature scaling, 80%-coverage referral + forced review/anatomy-null referral, Grad-CAM on `conv_head` (visual encoder only) + anatomy coeffs (§5.3–5.5, §7) | **Absent in Wundram et al.** |
| **Application / engineering** | Offline research scripts only | Flask + `InferenceService`, shared preprocessing, versioned safetensors bundle, SQLite audit log, security controls (§7–8) | **Different scope** |

---

## 4. Genuine Similarities, Differences & Empirical Risk Notes

### Genuine Similarities
1. Both use a **two-stage ROI-crop → OD/OC segmentation → clinical biomarker → logistic regression** paradigm.
2. Both treat **optic disc/cup segmentation variability** as diagnostically informative rather than relying solely on a single deterministic mask.
3. Both compare **uncertainty-aware anatomy** against a **visual CNN baseline** and examine **correlation with expert disagreement**.
4. Both explicitly reject clinical diagnostic claims and focus on interpretable components.

### Genuine Differences
1. **Multimodal late fusion (visual logits + vCDR summary stats)** vs **pure anatomy marginalization**.
2. **TTA perturbation spread ($K=16$)** from a deterministic external-trained segmenter vs **model-level probabilistic segmentation** (PHiSeg, Prob. U-Net, MC Dropout, ensembles) trained on multi-annotator masks including target dataset.
3. **3-class task** (Healthy / Glaucoma / Suspect) vs **binary task** (suspect vs not suspect).
4. **Domain-shifted zero-shot segmentation** (PAPILA never trains/tunes segmenter) vs **in-distribution segmentation**.
5. **Evaluation rigor:** Patient-grouped nested CV, **C1 shuffled-uncertainty control**, **patient-level bootstrap CIs**, **calibration**, **selective referral (R1)**, **corruption robustness (R2)**, and **Grad-CAM visual explanation**.

### Scientific Caution Derived from Wundram et al. (Table 1)
- In Wundram et al., probabilistic uncertainty gave a clear gain **for RTC** (`0.857 → 0.899` AUROC), **NOT for CDR alone** (`0.888` deterministic vs `0.869–0.890` probabilistic).
- Therefore, **a neutral or negative result for TTA vCDR spread in GlaucoTrust (M2 vs M1 / C1) is scientifically plausible and consistent with prior art.** Master Plan §6 & G4 already treat neutral/negative outcomes as acceptable.
- **No novelty claim is warranted prior to empirical results.** Even after WP7, any positioning should accurately cite Wundram et al. (2024) and frame differences strictly around TTA spread, late fusion, 3-class PAPILA evaluation, negative control (C1), and reliability/referral analysis.
