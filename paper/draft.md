# GlaucoTrust: Draft Manuscript (Pre-Experimental Protocol)

> **Status note:** This is a pre-experimental manuscript draft covering **Introduction**, **Related Work**, and **Methods** only. No experimental results are reported, no efficacy claims are made, and no models have been trained yet. It describes a research prototype and evaluation protocol, not a clinical diagnostic device.

---

## 1. Introduction

Glaucoma is a leading cause of irreversible blindness worldwide. In a systematic review and meta-analysis of 50 population-based studies among adults aged 40–80 years, Tham et al. (2014) estimated global glaucoma prevalence at 3.54% (95% credible interval, 2.09%–5.82%) and projected the number of affected individuals to rise from 64.3 million in 2013 to 76.0 million in 2020 and 111.8 million in 2040, disproportionately affecting Asia and Africa [1]. Retinal colour fundus photography is a widely used imaging modality for inspecting the optic nerve head (ONH), where ophthalmologists assess structural characteristics including the optic disc, the optic cup, and their relative vertical extent (the vertical cup-to-disc ratio, vCDR).

Automated image-based glaucoma assessment typically faces two intertwined limitations when deployed as a standalone classifier. Single black-box convolutional neural networks output class probabilities without explicit anatomical measurements, making disagreements or borderline cases difficult to inspect. Conversely, anatomy-based pipelines depend heavily on optic disc and optic cup segmentation masks, which exhibit substantial inter-observer variability and can degrade under camera or site shift. When a segmentation mask is inaccurate or invalid, reporting only a single point estimate of vCDR discards information about geometric stability and can silently propagate unreliable anatomy into downstream decisions.

GlaucoTrust is designed as a reproducible research prototype for three-class fundus photograph classification—**healthy**, **glaucoma**, and **glaucoma suspect**—combined with optic disc and cup visualization, test-time-augmentation (TTA) variability summaries, selective referral of uncertain or low-quality inputs, and visual-encoder attribution. The central **research question** is defined in the project Master Plan:

> *Do test-time-augmentation (TTA) spread features of the vertical cup-to-disc ratio (vCDR) improve three-class classification or selective risk beyond a single vCDR value and a shuffled-uncertainty control?*

Several methodological constraints frame this study. **All experimental outcomes are treated as open questions:** a neutral or negative answer to the research question is explicitly acceptable under the project's pre-specified gate criteria, especially given the small suspect class in the classification dataset (68 eyes, yielding wide uncertainty intervals around suspect recall near 0.5). Because the target classification dataset (PAPILA) originates from a single clinical site and a single camera model, no claims of cross-site generalization or clinical utility are supported by this protocol. Furthermore, **all segmentation training is strictly separated from PAPILA** so that zero-shot anatomical evaluation on PAPILA is not confounded by in-domain training or tuning.

---

## 2. Related Work

### 2.1 Optic Disc/Cup Segmentation and Glaucoma Datasets

Encoder–decoder architectures based on U-Net [12] remain a standard foundation for biomedical optic disc and cup segmentation, while compound-scaled backbones such as EfficientNet [13] provide compact, pretrained feature extractors for both segmentation encoders and fundus classification.

Public benchmark datasets used in glaucoma research differ substantially in clinical labels, camera hardware, and annotation availability:

- **PAPILA** (Kovalyk et al., 2022 [2]; author correction, 2024 [3]; Figshare v2 archive [4]) provides 488 paired colour fundus photographs from both eyes of 244 patients acquired with a single non-mydriatic camera (Topcon TRC-NW400), accompanied by three-class clinical diagnoses (333 healthy, 87 glaucoma, 68 suspect) and optic disc and cup contour annotations from two experts. The 2024 author correction updates funding acknowledgements only and does not alter images, labels, or contours [3].
- **REFUGE1** (Orlando et al., 2020 [5]; official challenge FAQ [6]) comprises 1,200 fundus photographs from Zeiss Visucam 500 (400 annotated training images with majority-vote disc/cup masks from seven experts) and Canon CR-2 (800 test images split into 400 offline and 400 online subsets).
- **REFUGE2** (Fang et al., 2022 [7]) extends REFUGE with additional camera domains including Topcon TRC-NW400; it is **excluded** from this study (Section 3.1) to avoid inferring dataset permissions from a preprint and to preserve cross-camera separation from PAPILA.
- **G1020** (Bajwa et al., 2020 [8]) describes 1,020 fundus photographs from 432 patients with disc/cup annotations; it is **excluded** from this study because no explicit dataset licence could be verified and its official host URLs were unreachable during auditing (Section 3.1).
- **Chákṣu** (Kumar et al., 2023 [10]) and **RIGA** (Almazroa et al., 2018 [11]) provide multi-annotator optic disc and cup masks and serve as the training and evaluation datasets in the closest prior work described below.

### 2.2 Propagating Segmentation Uncertainty into Glaucoma Classification

The closest prior work to GlaucoTrust is **Wundram et al. (2024)**, *"Leveraging Probabilistic Segmentation Models for Improved Glaucoma Diagnosis: A Clinical Pipeline Approach,"* published in *Proceedings of Machine Learning Research* (MIDL 2024, vol. 250, pp. 1725–1740) [9]. Wundram et al. already propagate optic disc and cup segmentation uncertainty into downstream glaucoma classification. Their five-stage pipeline uses a deterministic 7-level U-Net to crop a 320 × 320 region of interest around the optic nerve head, compares four uncertainty-aware segmentation approaches—Probabilistic U-Net [14], PHiSeg [15], Monte Carlo (MC) Dropout [16], and two U-Net ensembles (10 random seeds and 11 annotator-specific experts)—against a deterministic U-Net baseline, extracts a 360° Rim Thickness Curve (RTC; 720 angles aggregated into 72 bins) and a CDR baseline, fits binary logistic regression predicting *glaucoma suspect* versus *not glaucoma suspect*, and approximates marginalization over segmentation samples via Monte Carlo averaging.

In their Table 1 (trained on combined Chákṣu [10] and RIGA [11] and evaluated on the Chákṣu test split), Wundram et al. reported that probabilistic segmentation raised RTC AUROC from 0.857 (deterministic U-Net) up to 0.899 (10-seed ensemble), with PHiSeg showing the highest Pearson correlation to the mean expert prediction (0.653). Crucially for the design of GlaucoTrust, **that gain did not hold for CDR alone in their Table 1**: deterministic U-Net achieved 0.888 CDR AUROC, matching or exceeding Probabilistic U-Net (0.869), PHiSeg (0.882), MC Dropout (0.887), and the 10-seed ensemble (0.886), while the 11-expert ensemble reached 0.890. As noted in the GlaucoTrust Master Plan and prior-art review, this published pattern makes a neutral or negative outcome for vCDR-only spread features scientifically plausible.

Reviewing Wundram et al. (2024) and its publicly available code also identified several methodological points that inform GlaucoTrust's protocol:
1. Their segmentation models were trained on Chákṣu (the same target dataset used for downstream classification evaluation) using multi-annotator masks, whereas GlaucoTrust enforces strict external-only training for both the localiser and segmenter.
2. Their task is binary (*suspect* vs *not suspect*) without a standalone confidence-interval/bootstrap analysis, calibration study, selective-referral curve, corruption robustness suite, or shuffled-uncertainty negative control.
3. Inspection of their public repository revealed minor paper-versus-code discrepancies (e.g., coarse Youden threshold grid versus text mentioning 0.5; code reading vertical CDR where text mentions area CDR; silent exception fallback on invalid contours; and a per-image Dice aggregation bug in `dice_evaluation.py`). No code was copied from that repository, which lists no licence file.

### 2.3 Calibration, Selective Prediction, and Visual Attribution

Standard modern neural networks are often miscalibrated; Guo et al. (2017) [17] analyze expected calibration error (ECE) and demonstrate scalar post-hoc temperature scaling fitted on validation negative log-likelihood (NLL). Selective classification formalizes the accuracy–coverage trade-off via risk–coverage curves and the area under the risk–coverage curve (AURC), allowing high-risk inputs to abstain or be referred for expert review [18]. For convolutional classifiers, Grad-CAM [19] generates coarse spatial attribution maps from class-logit gradients with respect to a late convolutional layer. GlaucoTrust combines these standard techniques with a controlled late-fusion design rather than proposing new calibration, attribution, or uncertainty algorithms.

### 2.4 Summary of Scope Differences vs Wundram et al. (2024)

| Dimension | Wundram et al. (MIDL 2024) [9] | GlaucoTrust Protocol |
|---|---|---|
| Classification task | Binary (*suspect* vs *not suspect*) | Three-class (*healthy*, *glaucoma*, *suspect*) |
| Target-domain separation | Chákṣu trains segmenter & tests classifier | External-only localiser/segmenter training; PAPILA never trains or tunes either model |
| Uncertainty mechanism | Model-level probabilistic / MC Dropout / ensembles (N = 10, 11, or 100) | Input-perturbation TTA (K = 16) on one deterministic U-Net |
| Anatomy representation | 72-bin Rim Thickness Curve + CDR baseline | vCDR only (`mean`, `std`, `q05`, `q95`, `valid_rate`; `null` if `< 0.80`) |
| Integration | Monte Carlo marginalization over anatomy classifier | Feature-level late fusion (visual logits + vCDR stats) with visual-only fallback |
| Experimental controls | Deterministic U-Net, expert masks, standalone ResNet50 | `B0` (vCDR), `B1` (visual), `M1` (+vCDR), `M2` (+spread), `C1` (20-perm patient-level shuffle), `R1` (referral), `R2` (corruptions) |
| Statistical protocol | Single split; no CIs or calibration reported | 5 × 4 nested patient-grouped CV across 3 seeds; 2,000 patient-level bootstrap resamples; temperature scaling & ECE |

---

## 3. Methods

All design choices, hyperparameters, thresholds, and evaluation rules below are pre-specified in the project Master Plan (`docs/GlaucoTrust Master Plan.md`) and recorded human decisions (`docs/DECISIONS.md`). Thresholds represent chosen targets, not measured outcomes.

### 3.1 Datasets, Governance, and Exclusions

- **Classification and zero-shot segmentation evaluation — PAPILA v2 [2–4]:** 488 fundus photographs (244 patients, paired OD/OS eyes) with canonical raw diagnosis codes `0` (*healthy*, 333 eyes), `1` (*glaucoma*, 87 eyes), and `2` (*suspect*, 68 eyes). The raw code column `label_raw` is preserved alongside `label_mapped` with canonical `class_order = ["healthy", "glaucoma", "suspect"]` everywhere in manifests, models, configuration, and API schemas (*"Normal"* is UI display text only). No clinical tabular fields (e.g., intraocular pressure, pachymetry, axial length, or visual field mean deviation) are used as model inputs. Two experts' optic disc and cup contour files (`exp1`, `exp2`) are used strictly for zero-shot evaluation of the localiser and segmenter, never for training or tuning (`D4`).
  - *Archive provenance and caveats:* The downloaded Figshare v2 archive (`PAPILA.zip`, DOI `10.6084/m9.figshare.14798004.v2`, 590,857,635 bytes, MD5 `7d73fc5157d44b221a62ed5a4baf3779`, SHA-256 `15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D`) was verified by the project owner as **permitted for academic use under GPL 3.0**. Three archival discrepancies are documented transparently: (i) the Figshare REST API returns `null` licence fields [4] whereas institutional records list `GPL 3.0+`; (ii) no `LICENSE` file is bundled inside `PAPILA.zip` and its internal `README.md` reads `# PAPILAv1.1`; and (iii) `ExpertsSegmentations/Contours/` contains 11 extra `" 2.txt"` duplicate files that differ from their originals solely by `LF` versus `CRLF` line endings (zero coordinate differences). Per approved decision `D16`, all code reads the original canonical contour files and ignores the `" 2.txt"` copies without deleting or renaming any raw file.
- **External localiser and segmenter training — REFUGE1 only [5, 6] (pending acquisition):** The official REFUGE1 FAQ explicitly permits research publication with appropriate citation under truthful, non-anonymous registration [6]. Training uses the 400 annotated training images (majority-vote disc/cup BMP masks encoded as `0` = cup, `128` = disc ring, `255` = background), distinguished strictly from the 800 test images (400 offline, 400 online). **As of this draft, REFUGE1 registration and download remain pending and must be completed before any WP3 work (`D1`, `D2`, `D17`).**
- **Excluded datasets:** **REFUGE2** [7] is excluded (`D2`) to avoid inferring permissions from a preprint and to prevent camera-model overlap (Topcon TRC-NW400) with PAPILA. **G1020** [8] is unavailable because its official DFKI URLs returned HTTP `404`/`403` and no explicit dataset licence could be verified; third-party mirrors are prohibited. Per the Master Plan §4 fallback rule, external segmentation training proceeds with **REFUGE1 only**.

### 3.2 Data Manifest, Mask Rasterization, and Automated Duplicate Screening

Each eligible eye occupies one row in a 19-column manifest (`image_id`, `dataset_id`, `dataset_version`, `patient_id`, `eye`, `label_raw`, `label_mapped`, `image_path`, `sha256`, `phash`, `disc_mask_exp1`, `cup_mask_exp1`, `disc_mask_exp2`, `cup_mask_exp2`, `role`, `outer_fold_s11`, `outer_fold_s22`, `outer_fold_s33`, `exclude_reason`), validated against Pydantic v2 schema constraints that reject excluded dataset identifiers (`g1020`, `refuge2`). SHA-256 checksums are computed in WP0 (`scripts/audit.py`), and 64-bit perceptual hashes (`pHash`) are computed in WP2 (`scripts/make_splits.py`, `D8`).

Both experts' PAPILA contours are rasterized (column 0 = x, column 1 = y, matching the dataset's `HelpCode/utils.py`) to binary `0`/`255` PNG masks (1,952 masks total, originals only per `D16`). Pre-specified annotation edge-case rules (`D11`) govern all missing, empty, or invalid masks: corrupt or out-of-bounds files trigger a hard failure during manifest construction; missing or empty external disc masks are logged and excluded from training/validation; empty external cup masks with valid discs are retained for localiser training only and flagged for review before segmenter training; missing/degenerate PAPILA evaluation contours never drop an eye from classification cross-validation and are excluded only from the affected expert's segmentation metric with explicit counts.

Under Master Plan §4, all image pairs with 64-bit `pHash` Hamming distance ≤ 6 are designated for human visual review. In PAPILA v2, exact SHA-256 produced zero duplicate files, whereas `pHash` ≤ 6 flagged 308 cross-patient pairs (0 same-patient; distance distribution: 10 at distance 2, 57 at distance 4, 241 at distance 6) driven by shared circular aperture borders of the Topcon TRC-NW400 camera. **Deviation (`D19`): Duplicate screening of those 308 pairs was performed automatically, NOT by human visual review.** With explicit human approval, `scripts/screen_duplicates.py` applies an automated fundus vessel-feature screen designed to ignore the black border:
1. Downscale each RGB image to 1,024 px width and construct a fundus interior mask (max-channel > 15, morphological open/close, largest connected component, hole filling, eroded inward by 4.5% of the shorter dimension).
2. Stretch green-channel intensities inside the eroded mask using the 1st–99th percentiles (filling exterior pixels with the interior median to suppress border spikes), then apply CLAHE (`clipLimit = 3.0`, `tileGridSize = (8, 8)`).
3. Detect SIFT keypoints [20] (`nfeatures = 3000`, `contrastThreshold = 0.01`) strictly inside the eroded mask, match via L2 brute-force search with Lowe's ratio test (0.75, keeping unique best `trainIdx` matches), and verify geometric consistency using RANSAC [21] partial affine similarity estimation (`estimateAffinePartial2D`, reprojection threshold 5.0 px, max iterations 2,000, confidence 0.995).
4. **Control-only calibration before inspecting any candidate pair:** Validate on 150 positive controls (25 distinct-patient images × 6 synthetic transforms: +15° rotation, +90° rotation, ±4% shift, 15% inward crop, brightness/gamma shift, and combined rotate+shift+crop+gamma+JPEG q=70) against 200 independent random cross-patient negative controls (100 same-laterality, 100 any-laterality, excluding all 308 candidates). A separation gap of at least 10 inliers (`min_pos - max_neg ≥ 10`) is required before fixing `threshold = max_neg + max(3, floor(0.25 × gap))`; a safety flag also triggers if either image yields fewer than 50 keypoints.

*Stated limitations of the automated screen:* It is **not human review**. It cannot detect different photographs of the same person's contralateral eye (`OD` vs `OS`), intentionally omits horizontal-flip matching (to avoid false positives between mirror-symmetric left/right arcades across different patients), and relies on synthetic transforms that do not fully reflect real multi-visit focus loss, media opacity, gaze shifts, or > 15% cropping. No images were excluded or merged automatically; **human review remains mandatory and `PENDING` for any pair flagged by this screen**.

### 3.3 Cross-Validation Split Protocol and `scikit-learn` Constraint

Classification experiments use **5 outer folds** partitioned by `StratifiedGroupKFold` grouped by `patient_id` across three fixed split seeds (`11`, `22`, `33`), with **4 grouped inner folds** nested inside each outer-training set. Both eyes of a patient always occupy the same fold in every split and seed.

During WP2, `scikit-learn 1.6.1` was identified as affected by the `StratifiedGroupKFold(shuffle=True)` stratification bug fixed in `scikit-learn 1.8.0` (PR #32540 [22, 23]). An explicit version guard in `scripts/make_splits.py` refuses to execute below `1.8.0`. Per `D18`, `pyproject.toml` requires `scikit-learn>=1.8.0,<2` and `requirements-lock.txt` pins `scikit-learn==1.9.1` (because `1.10.0` was blocked on the local Windows host by Application Control policy; no policy was bypassed). The fold split assignment is locked once without seed tuning via deterministic SHA-256 hash (`fold_hash`), and outer-test fold scoring is restricted exclusively to `scripts/evaluate_outer.py` (assigned to WP4), which appends timestamp, commit, config hash, and reason to an append-only `reports/test_ledger.csv`.

### 3.4 Models and Training Configuration

Training and serving share one preprocessing package and exchange only a versioned model bundle. Normalisation uses ImageNet channel means and standard deviations; training seed is fixed at `42` across split seeds.

- **Disc localiser (WP3):** U-Net [12] with an ImageNet-pretrained EfficientNet-B0 [13] encoder predicting a single disc channel on full images letterboxed (black padding, value 0) to 512 × 512. Bilinear resizing is used for RGB images and nearest-neighbour resizing for binary masks (`D11`). The ONH crop is a square centered on the predicted disc bounding box with side length `3 × max(width, height)` and black padding. Localisation fails if no predicted disc component covers at least 0.1% of the image area.
- **Disc/cup segmenter (WP5):** Identical U-Net + EfficientNet-B0 architecture predicting two sigmoid channels (disc, cup) on 512 × 512 ONH crops with mask threshold 0.5. Training crops derive from ground-truth REFUGE1 discs with random scale in `[2.5, 3.5]` and shift up to 10% of disc diameter. Both localiser and segmenter train with `0.5 × soft Dice + 0.5 × BCE` (per-image Dice, ε = 10⁻⁶, `D11`), AdamW [24] (`lr = 3e-4`, `weight_decay = 1e-4`), batch size 8, up to 100 epochs, and early-stopping patience 15 on a dataset-stratified 15% external validation split (patient-grouped where IDs exist, disclosed if image-level). Per `D4`, **no PAPILA-informed tuning or performance-driven retries are permitted at gates G1 or G3**.
- **Visual classifier (WP4):** `timm` `efficientnet_b0` [13] with ImageNet weights consuming 384 × 384 crops produced **by the localiser** (never from expert contours). It trains with balanced training-fold class weights `N / (3 × n_c)` (`D10`), weighted cross-entropy, AdamW (`weight_decay = 1e-4`), constant learning rate, batch size 16, head-only warmup for 5 epochs (`lr = 1e-3`), followed by full-layer fine-tuning for up to 40 epochs (patience 8 on inner macro-F1 starting after unfreezing). Learning-rate search covers `{1e-4, 3e-5}` only, selecting the rate with highest mean inner macro-F1 across the 4 inner folds; FP32 is the default precision (AMP requires separate approval per `D10`). Augmentations comprise horizontal flip, ±10° rotation, and ±0.15 brightness/contrast jitter. The outer-train encoder is refitted using the selected learning rate and median best inner epoch.
- **Compute rule (`D3`, `D6`):** Total nested classifier runs equal `5 × 3 × (2 × 4 + 1) = 135`. Per Master Plan §6, an FP32 one-epoch Tesla T4 benchmark applies the conservative projection `135 × (5 × t_head + 40 × t_full) / 3600`: if projected compute exceeds 60 GPU hours, seeds reduce to `{11, 22}` (90 runs); otherwise all three seeds (`11, 22, 33`) are retained.

### 3.5 Test-Time Augmentation (TTA) and vCDR Features (WP6)

For each successfully localised eye, the deterministic segmenter runs `K = 16` test-time augmentations: horizontal flip `{no, yes}` × rotation `{-10°, -5°, +5°, +10°}` × gamma `{0.9, 1.1}` (applied in `[0, 1]` RGB prior to ImageNet normalisation, with constant black rotation borders, `D12`). Predicted continuous probability maps are inverse-warped back to original crop coordinates using **bilinear interpolation** and thresholded at `0.5` before post-processing (`D12`):

1. Retain the largest connected component of disc and cup separately.
2. Compute `outside = area(cup − disc) / area(cup)`.
3. A TTA sample is **valid** iff disc and cup are non-empty, `outside ≤ 0.05`, and disc does not touch the crop border.
4. For valid samples, clip `cup = cup & disc` and compute `vCDR = vertical_extent(cup) / vertical_extent(disc)` using inclusive vertical extent (`y_max − y_min + 1`, `D12`).
5. Aggregate `mean`, population `std` (`ddof = 0`), linear quantiles `q05` and `q95`, and `valid_rate = n_valid / 16`. **`q05–q95` is explicitly a TTA perturbation spread, not a confidence interval.**
6. Anatomy is marked `available` iff `valid_rate ≥ 0.80` (`n_valid ≥ 13`); otherwise anatomy is `null` (never replaced by zero).

When ground-truth annotations are valid but predicted masks fail (`D11` §C): empty predicted masks or localisation failures receive `Dice = 0` and `IoU = 0` with undefined vCDR error; non-empty predicted masks failing a validity check (`outside > 0.05` or touching border) retain their computed `Dice` and `IoU` with undefined vCDR error. In all cases, `n_vcdr_undefined` is reported alongside MAE, counted against `valid_rate`, and listed by `image_id`.

### 3.6 Late Fusion, Calibration, Quality Gate, Referral, and Explanation (WP7–WP8)

- **Fusion (`B0`, `M1`, `M2`):** L2-regularised logistic regression with standardised inputs, balanced class weights, and `C ∈ {0.01, 0.1, 1, 10}` selected by inner log-loss strictly on **out-of-fold** visual logits:
  - `B0`: point vCDR only (TTA mean vCDR per `D5`; coverage reported explicitly).
  - `B1`: visual classifier only (primary baseline).
  - `M1`: 3 visual logits + TTA mean vCDR.
  - `M2`: `M1` inputs + `std`, `q05`, `q95`, and `valid_rate`.
  Rows with `null` anatomy are excluded from fusion training and routed to the visual-only fallback at test time.
- **Negative control (`C1`):** `M2` evaluated over 20 permutations shuffling the uncertainty features (`std`, `q05`, `q95`, `valid_rate`) across patients while keeping each patient's OD/OS pair together, performed separately in training and test sets (`D13`).
- **Calibration and selective referral (`R1`):** Separate bounded scalar temperatures (`T ∈ [0.05, 10.0]`) are fitted for fusion and visual-only paths by minimizing inner-OOF NLL (`D13`) [17]. Referral thresholds equal the 20th percentile of cross-fitted calibrated maximum probability (target 80% coverage). Forced referral applies whenever quality status is `"review"` or anatomy is `"unavailable"`. Experiment `R1` compares probability-based versus `vCDR std`-based referral at 80% coverage (reporting coverage both with and without forced referrals).
- **Quality gate (`D9`, §5.4):** Reject undecodable images, shorter side `< 512 px`, or mean brightness `< 10` or `> 245` (upload API returns HTTP `422 BAD_DIMENSIONS` for `< 512 px` / `> 25 MP`, and HTTP `200 rejected_quality` for near-black/near-white). Flag `"review"` when Laplacian variance, brightness, or contrast falls outside the 1st–99th percentile inside the fundus mask of the run's training images (`review_bounds_source: "run_train_fundus_mask_p01_p99"`, `D14`). Quality `"review"` never removes eyes from evaluation metrics.
- **Visual explanation:** Grad-CAM [19] computed on `conv_head` for the visual logit of the displayed class; the application explicitly states that Grad-CAM explains the visual encoder only, while anatomy regression coefficients are listed separately.
- **Robustness (`R2`, `D13`):** Apply corruptions—Gaussian blur `σ ∈ {1, 2, 4}`, brightness/contrast factors `{0.6, 0.8, 1.2, 1.4}`, and JPEG quality `{70, 50, 30}`—to **raw images before the quality gate** and localiser, reporting rejection/forced-referral rates and end-to-end all-eye metrics.

### 3.7 Metrics, Rejection Accounting, Statistical Testing, and Gates

- **Primary metric:** macro-F1. **Secondary metrics:** suspect recall, area under the risk–coverage curve (AURC [18]), per-class precision/recall/specificity/F1, balanced accuracy, confusion matrix, one-vs-rest AUC, 10 equal-width-bin ECE [17], Brier score, Dice, IoU, vCDR MAE, and Spearman correlation / error-detection AUROC of `vCDR std` against vCDR error and inter-expert disagreement.
- **Unified offline rejection rule (`D9`):** Every quality-rejected or localisation-failed eye enters an explicit `"rejected_no_pred"` column in the confusion matrix, is never assigned a predicted class, counts as a false negative for its true class (keeping every eligible eye in denominators), and is ranked at lowest confidence (`0.0`) in risk–coverage/AURC calculations using **tie-averaging only**. Probabilistic calibration/ranking metrics (`ECE`, `Brier`, `OvR AUC`) are computed on predicted eyes only with `n_excluded_no_probs` reported alongside every value. All models (`B0`, `B1`, `M1`, `M2`, `C1`, `R1`) evaluate on the identical eye set.
- **Statistical inference:** 2,000 patient-level bootstrap resamples; each split seed's metric is computed within each resample and averaged across seeds (never selecting a single best seed).
- **Pre-specified gates (`G1`, `G3`, `G4`):**
  - `G1` (WP3): full disc inside localiser crop on ≥ 95% of PAPILA eyes (mean across both experts); no PAPILA-informed retry (`D4`).
  - `G2` (WP4): `B1` macro-F1 exceeds majority class; rerun reproducibility delta reported.
  - `G3` (WP5): disc Dice ≥ 0.90, cup Dice ≥ 0.75, vCDR MAE ≤ 0.10, valid rate ≥ 90% (mean across experts); if failed, no PAPILA-informed retry (`D4`), report anatomy negative, and label `M1`/`M2` exploratory.
  - `G4` (WP7): claim improvement for `M2` **only** if the 95% patient-level bootstrap interval of `M2 − M1` macro-F1 excludes zero, `M2` exceeds the 95th percentile of `C1`, **and** `G3` passed; otherwise report neutral or negative.

### 3.8 Application Contract and Reproducibility Architecture (WP1, WP9)

The prototype serves a single localhost-only Flask process calling one `InferenceService`, backed by a versioned bundle containing `manifest.json` (SHA-256 checksums, commit, data/fold hashes, `class_order`, preprocessing version), `localizer.safetensors`, `segmenter.safetensors`, `classifier.safetensors`, `fusion.json`, `calibration.json`, and `policy.yaml`. Startup verifies all six required bundle files, SHA-256 checksums, and matching `class_order` (`D14`). Endpoints (`GET /`, `POST /api/v1/predict`, `GET /api/v1/results/{id}/artifacts/{name}`, `GET /api/v1/health`, `GET /api/v1/model-info`) use Pydantic v2 schemas with a top-level `referral` object and `prediction = null` on quality rejection or localisation failure, SQLite audit logging (12-column `predictions` table), single-flight locking, EXIF-stripping re-encode, CSRF protection, cross-origin rejection, `nosniff`/`no-store` artifact headers, and 24-hour artifact expiry cleanup. Only after evaluation completes is a demo model refitted on all PAPILA data (shipping `M2` only if `G4` passes, else `B1`); training-set scores of the refitted demo model are never reported.

---

## References

All links below were opened and verified on 2026-12-22.

1. Tham, Y.-C., Li, X., Wong, T. Y., Quigley, H. A., & Aung, T. (2014). Global prevalence of glaucoma and projections of glaucoma burden through 2040: a systematic review and meta-analysis. *Ophthalmology*, 121(11), 2081–2090. https://pubmed.ncbi.nlm.nih.gov/24974815/
2. Kovalyk, O., Morales-Sánchez, J., Verdú-Monedero, R., Sellés-Navarro, I., Palazón-Cabanes, A., & Sancho-Gómez, J.-L. (2022). PAPILA: Dataset with fundus images and clinical data of both eyes of the same patient for glaucoma assessment. *Scientific Data*, 9, 291. https://doi.org/10.1038/s41597-022-01388-1 (PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC9184612/)
3. Kovalyk, O., Morales-Sánchez, J., Verdú-Monedero, R., Sellés-Navarro, I., Palazón-Cabanes, A., & Sancho-Gómez, J.-L. (2024). Author Correction: PAPILA: Dataset with fundus images and clinical data of both eyes of the same patient for glaucoma assessment. *Scientific Data*, 11, 391. https://doi.org/10.1038/s41597-024-03175-6 (PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC11024128/)
4. PAPILA Dataset v2 (Figshare API metadata record, DOI `10.6084/m9.figshare.14798004.v2`, published 2022-05-06). https://api.figshare.com/v2/articles/14798004/versions/2
5. Orlando, J. I., Fu, H., Breda, J. B., van Keer, K., Bathula, D. R., Diaz-Pinto, A., et al. (2020). REFUGE Challenge: A unified framework for evaluating automated methods for glaucoma assessment from fundus photographs. *Medical Image Analysis*, 59, 101570. https://doi.org/10.1016/j.media.2019.101570 (preprint: https://arxiv.org/abs/1910.03667)
6. REFUGE Challenge — Official Frequently Asked Questions (Q&A). https://refuge.grand-challenge.org/QandA/
7. Fang, H., Li, F., Wu, J., Fu, H., Sun, X., et al. (2022). REFUGE2 Challenge: A Treasure Trove for Multi-Dimension Analysis and Evaluation in Glaucoma Screening. *arXiv preprint*. https://arxiv.org/abs/2202.08994
8. Bajwa, M. N., Singh, G. A. P., Neumeier, W., Malik, M. I., Dengel, A., & Ahmed, S. (2020). G1020: A Benchmark Retinal Fundus Image Dataset for Computer-Aided Glaucoma Detection. *arXiv preprint* / IJCNN 2020. https://arxiv.org/abs/2006.09158
9. Wundram, A. M., Fischer, P., Wunderlich, S., Faber, H., Koch, L. M., Berens, P., & Baumgartner, C. F. (2024). Leveraging Probabilistic Segmentation Models for Improved Glaucoma Diagnosis: A Clinical Pipeline Approach. *Proceedings of Machine Learning Research* (MIDL 2024), 250, 1725–1740. https://proceedings.mlr.press/v250/wundram24a.html (PDF: https://raw.githubusercontent.com/mlresearch/v250/main/assets/wundram24a/wundram24a.pdf)
10. Kumar, J. R. H., Seelamantula, C. S., Gagan, J. H., Kamath, Y. S., et al. (2023). Chákṣu: A glaucoma specific fundus image database. *Scientific Data*, 10, 70. https://doi.org/10.1038/s41597-023-01943-4 (Author Correction: https://doi.org/10.1038/s41597-023-02084-4)
11. Almazroa, A. A., Alodhayb, S., Osman, E., Ramadan, E., Hummadi, M., Dlaim, M., Alkatee, M., Raahemifar, K., & Lakshminarayanan, V. (2018). Retinal fundus images for glaucoma analysis: the RIGA dataset. *SPIE Medical Imaging 2018: Imaging Informatics for Healthcare, Research, and Applications*. https://doi.org/10.1117/12.2293584
12. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *arXiv preprint*. https://arxiv.org/abs/1505.04597
13. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *arXiv preprint*. https://arxiv.org/abs/1905.11946
14. Kohl, S. A. A., Romera-Paredes, B., Meyer, C., De Fauw, J., et al. (2018). A Probabilistic U-Net for Segmentation of Ambiguous Images. *arXiv preprint*. https://arxiv.org/abs/1806.05034
15. Baumgartner, C. F., Tezcan, K. C., Chaitanya, K., Hötker, A. M., et al. (2019). PHiSeg: Capturing Uncertainty in Medical Image Segmentation. *arXiv preprint*. https://arxiv.org/abs/1906.04045
16. Gal, Y., & Ghahramani, Z. (2015). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. *arXiv preprint*. https://arxiv.org/abs/1506.02142
17. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *arXiv preprint*. https://arxiv.org/abs/1706.04599
18. Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *arXiv preprint*. https://arxiv.org/abs/1705.08500
19. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *arXiv preprint*. https://arxiv.org/abs/1610.02391
20. Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. *International Journal of Computer Vision*, 60(2), 91–110. https://doi.org/10.1023/B:VISI.0000029664.99615.94
21. Fischler, M. A., & Bolles, R. C. (1981). Random sample consensus. *Communications of the ACM*, 24(6), 381–395. https://doi.org/10.1145/358669.358692
22. scikit-learn Pull Request #32540: *FIX stratification in StratifiedGroupKFold when shuffle=True* (merged 2025-10-29). https://github.com/scikit-learn/scikit-learn/pull/32540
23. scikit-learn Version 1.8 Release Notes. https://scikit-learn.org/stable/whats_new/v1.8.html
24. Loshchilov, I., & Hutter, F. (2017). Decoupled Weight Decay Regularization. *arXiv preprint*. https://arxiv.org/abs/1711.05101
