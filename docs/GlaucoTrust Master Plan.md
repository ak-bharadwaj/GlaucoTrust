# GlaucoTrust: Master Plan

Dated 03 December 2026. **This is the only planning document.** It replaces ADD v1.0, ADD v2 and the earlier execution plan. Do not read those for instructions.
All design decisions are made here. Thresholds are chosen targets, not measured results.

---

## 1. Project

**What:** a research prototype that classifies a retinal fundus photograph as Normal, Glaucoma Suspect or Glaucoma, shows disc/cup anatomy with its variability, refers doubtful cases and explains the visual model. It is not a diagnostic device.

**Research question:** do test-time-augmentation (TTA) spread features of the vertical cup-to-disc ratio (vCDR) improve three-class classification or selective risk beyond a single vCDR value and a shuffled-uncertainty control?

**Novelty:** none is claimed yet. Wundram et al., "Leveraging Probabilistic Segmentation Models for Improved Glaucoma Diagnosis: A Clinical Pipeline Approach", MIDL 2024, already propagates segmentation uncertainty into classification. WP0 reads it in full and writes the differences.

**Built:** disc localiser, disc/cup U-Net, EfficientNet-B0 classifier, TTA vCDR, late fusion, calibration, referral, Grad-CAM, Flask demo.
**Not built:** ViT, ResNet50, deep ensemble, MC dropout, distribution embedding, external classification test, patient records, public deployment.

## 2. Rules for the executing agent

1. One work package (WP) at a time. At each GATE, stop and report. Continue only after written approval.
2. Every reported number comes from a committed script and cites a run ID and output file.
3. Never edit a test, threshold, split, hash or label mapping to make a check pass.
4. PAPILA images and masks never train or tune the localiser or segmenter.
5. Outer-test folds are scored only by `scripts/evaluate_outer.py`, which appends time, commit, config hash and reason to `reports/test_ledger.csv`. Never delete rows.
6. No stub, synthetic or placeholder result in `reports/`.
7. No dataset, patient image or checkpoint in git or CI.
8. Never accept terms, register accounts or download gated data. Ask the human.
9. On a missing detail, contradiction or unavailable resource with no fallback written here: stop and ask.
10. Changing this plan needs approval and an entry in `docs/DECISIONS.md`.

## 3. People

| Who | Does |
|---|---|
| Human team | Terms, downloads, GPU, guide sign-off, gate approvals |
| Antigravity | Code, tests, runs, reports |
| Independent reviewer | Re-runs checks from a fresh clone, recomputes metrics |

## 4. Data

| Dataset | Use |
|---|---|
| PAPILA | The only classification set: 488 eyes, 244 patients; 333 healthy, 87 glaucoma, 68 suspect. Two experts' disc/cup contours used to test segmentation |
| REFUGE | Localiser and segmenter training |
| G1020 | Localiser and segmenter training |

- PAPILA raw codes: 0 healthy, 1 glaucoma, 2 suspect. Verify against the files and the 2024 correction. Keep `label_raw`.
- No clinical fields (pressure, visual field and so on) as model inputs. No classes filled from other datasets.
- PAPILA terms: the paper is CC BY 4.0; a university portal lists the dataset as GPL 3.0+. The human confirms on the dataset page. If academic use is not permitted, stop the project and re-scope.
- If only one of REFUGE or G1020 is usable, train on that one and record it. If neither, stop.

**Manifest, one row per eye:**
```
image_id, dataset_id, dataset_version, patient_id, eye, label_raw, label_mapped,
image_path, sha256, phash, disc_mask_exp1, cup_mask_exp1, disc_mask_exp2,
cup_mask_exp2, role, outer_fold_s11, outer_fold_s22, outer_fold_s33, exclude_reason
```
Duplicate check: 64-bit perceptual hash, Hamming distance <= 6 goes to human review.

## 5. Architecture

One Flask process calling one InferenceService. Training and serving share one preprocessing package and exchange only a versioned model bundle.

```
upload -> validate -> quality gate -> localise disc -> ONH crop
                                                        |-> EfficientNet-B0 -> visual logits
                                                        |-> U-Net x16 TTA   -> vCDR features
          visual logits + features -> fusion, or visual-only fallback
          -> temperature -> referral -> Grad-CAM -> report + SQLite audit
```

### 5.1 Models

**Localiser:** U-Net with EfficientNet-B0 encoder, disc only, image letterboxed to 512.
**Crop:** square, side 3 x the larger disc bounding-box dimension, black padding. Localisation fails if no disc component covers at least 0.1% of the image.
**Segmenter:** same architecture, two sigmoid channels (disc, cup), 512 crop, mask threshold 0.5. Training crops from ground-truth discs, scale 2.5-3.5, shift up to 10% of disc diameter.
**Localiser and segmenter training:** Dice + BCE, AdamW lr 3e-4, weight decay 1e-4, batch 8, max 100 epochs, patience 15 on a 15% external validation split (patient-grouped where IDs exist, otherwise disclosed).
**Classifier:** timm `efficientnet_b0`, ImageNet weights, 384 crop from the localiser, never from expert contours. Weighted cross-entropy (training-fold weights), AdamW, batch 16. Head only 5 epochs at lr 1e-3, then all layers, max 40 epochs, patience 8 on inner macro-F1. Search lr {1e-4, 3e-5} only. Augment: horizontal flip, rotation 10 degrees, brightness and contrast 0.15.
**Normalisation:** ImageNet mean and standard deviation. Training seed 42.

### 5.2 TTA and vCDR

K = 16: horizontal flip {no, yes} x rotation {-10, -5, 5, 10} x gamma {0.9, 1.1}. Invert every mask to original coordinates first.
```
disc = largest_component(disc);  cup = largest_component(cup)
outside = area(cup - disc) / area(cup)
valid = disc and cup non-empty, outside <= 0.05, disc not touching crop border
cup = cup & disc
vCDR = vertical_extent(cup) / vertical_extent(disc)
features = mean, std, q05, q95 over valid samples; valid_rate = n_valid / 16
available = valid_rate >= 0.80, otherwise anatomy = null (never zero)
```
q05-q95 is a TTA spread, not a confidence interval.

### 5.3 Fusion, calibration, referral

- L2 logistic regression, standardised inputs, balanced class weights, C in {0.01, 0.1, 1, 10} by inner log-loss.
- M1 inputs: 3 visual logits + TTA mean vCDR. M2 adds std, q05, q95, valid_rate.
- Rows without anatomy are excluded from fusion training; at test they take the visual-only output.
- Fusion and visual-only paths each get their own temperature and threshold, fitted on cross-fitted inner predictions.
- Threshold = 20th percentile of calibrated maximum probability (target coverage 80%).
- Referral is forced if quality is "review" or anatomy is unavailable.
- Referral experiments score thresholds alone; also report coverage including forced referrals.

### 5.4 Quality gate

Reject: undecodable, shorter side < 512 px, or mean brightness < 10 or > 245.
Review: Laplacian variance, brightness or contrast outside the 1st-99th percentile of that run's training images, measured inside the fundus mask. It never removes eyes from evaluation metrics.

### 5.5 Explanation

Grad-CAM on `conv_head` for the visual logit of the displayed class. The UI states that it explains the visual encoder only; anatomy coefficients are listed separately.

## 6. Validation and experiments

- Outer: 5 folds, StratifiedGroupKFold by patient, split seeds 11, 22, 33. Inner: 4 grouped folds of each outer-train set.
- Fusion trains only on out-of-fold visual logits. Refit the encoder on all outer-train data, epochs = median best inner epoch.
- Classifier runs: 5 outer x 3 seeds x (2 lr x 4 inner + 1 refit) = 135.
- Compute rule, decided at WP0: if the benchmark projects more than 60 GPU hours for these runs, use seeds 11 and 22 only (90 runs). Assumed hardware: one GPU with at least 8 GB.

| ID | Experiment | Question |
|---|---|---|
| S0 | External-trained segmenter tested on PAPILA | Is segmentation usable? |
| B0 | Point vCDR only, logistic regression | How far does anatomy alone go? |
| B1 | Visual only | Primary baseline |
| M1 | B1 + point vCDR | Does anatomy help? |
| M2 | M1 + uncertainty features | Does uncertainty help? |
| C1 | M2 with uncertainty features shuffled across patients, train and test separately, 20 permutations | Is the M2 gain real? |
| R1 | Referral by probability vs by vCDR std, 80% coverage | Which refers better? |
| R2 | Blur sigma {1,2,4}; brightness and contrast factor {0.6,0.8,1.2,1.4}; JPEG quality {70,50,30} | Where does it break? |

Also report vCDR std against vCDR error (Spearman, error-detection AUROC) and against expert disagreement.

**Metrics:** primary macro-F1. Secondary: suspect recall, area under risk-coverage curve. Also per-class precision, recall, specificity, F1, balanced accuracy, confusion matrix, one-vs-rest AUC, ECE (10 bins), Brier, Dice, IoU, vCDR MAE.
An eye with failed localisation counts as a classification error; report the count.
**Statistics:** 2000 patient-level bootstrap resamples; compute each seed's metric in each resample, then average. Never pick the best seed.
**Expectation:** 68 suspect eyes make suspect recall imprecise (about plus or minus 0.12 near 0.5). A neutral result is acceptable.

## 7. Application

| Endpoint | Behaviour |
|---|---|
| `GET /` | Upload page and limitations |
| `POST /api/v1/predict` | Field `image` |
| `GET /api/v1/results/{id}/artifacts/{name}` | Only disc, cup, spread, gradcam |
| `GET /api/v1/health` | 200 only if bundle loaded and checksums match |
| `GET /api/v1/model-info` | Bundle, preprocessing, threshold versions |

| Condition | HTTP | status / code |
|---|---|---|
| Success, referral or anatomy fallback | 200 | completed |
| Localisation failure (prediction null, referred) | 200 | completed |
| Quality reject (prediction null) | 200 | rejected_quality |
| Corrupt or missing file | 400 | INVALID_IMAGE |
| Over 10 MB | 413 | FILE_TOO_LARGE |
| Not JPEG/PNG by content | 415 | UNSUPPORTED_TYPE |
| Shorter side < 512 or over 25 MP | 422 | BAD_DIMENSIONS |
| Busy / model unavailable | 503 | BUSY / MODEL_UNAVAILABLE |
| Unexpected, no traceback | 500 | INTERNAL |

Undersized images return 422 at upload; near-black or near-white images return rejected_quality.

**Response:**
```json
{"request_id":"uuid","status":"completed",
 "quality":{"status":"pass","reasons":[]},
 "prediction":{"class":"...","probabilities":{},"calibrated":true,"path":"fusion",
   "review_status":"auto","review_reasons":[]},
 "anatomy":{"status":"available","vcdr_mean":null,"vcdr_std":null,
   "vcdr_tta_q05_q95":null,"valid_rate":null},
 "artifacts":{},"bundle_version":"...","disclaimer":"Research prototype; not a clinical diagnosis."}
```

**Module contracts:**
```
QualityService.assess(img)           -> status, scores, reasons
Localizer.find_disc(img)             -> ok, box, transform
Segmenter.samples(crop, k=16)        -> mask pairs in original coordinates
Anatomy.summarize(samples)           -> status, features
Classifier.predict(crop)             -> logits
DecisionService.decide(vis, anat, q) -> path, probabilities, review, reasons
Explainer.gradcam(crop, class_id)    -> heatmap, layer
ReportBuilder.build(...)             -> schema-validated response
```

**Audit table:** `predictions(request_id PK, created_at, bundle_version, image_sha256, status, quality_json, anatomy_json, probs_json, path, review_status, latency_ms, error_code)`

**Security:** localhost only, debug off, re-encode uploads and strip EXIF, generated names, pixel cap before decode, delete images and artifacts after 24 hours, CSRF on the form, no images or file names in logs, one inference at a time, safetensors weights with checksums.

**Model bundle:** `manifest.json` (checksums, commit, data and fold hashes, class order, preprocess version), `localizer.safetensors`, `segmenter.safetensors`, `classifier.safetensors`, `fusion.json`, `calibration.json`, `policy.yaml`.

**Demo model:** after evaluation, refit on all PAPILA: most frequently selected lr, median epochs; fusion, temperature and threshold from 5-fold out-of-fold predictions. Ship M2 only if it passes G4, otherwise ship B1. Never report scores of this model on its training data.

## 8. Code

Python 3.12; PyTorch, torchvision, timm, segmentation-models-pytorch, OpenCV, Pillow, NumPy, scikit-learn, imagehash, safetensors, pydantic, Flask, pytorch-grad-cam, pytest, ruff. Exact versions in a lock file.
```
glaucotrust/
  pyproject.toml  app.py  README.md  docs/
  configs/  data/(raw ignored, manifests, splits)  reports/
  src/glaucotrust/ contracts data preprocessing quality models anatomy
                   uncertainty fusion evaluation explain services api
  scripts/  tests/(unit, integration, api, synthetic fixtures)
```
**Required tests:** no patient across any fold; training and serving tensors identical; crop and TTA inverse round-trip; synthetic circles give known vCDR; invalid masks flagged; fusion rows never from an encoder trained on that patient; every error-table row; response schema; bad checksum or class order stops startup.
CI: ruff and tests with stub models on every pull request.

## 9. Schedule, work packages and gates

Each WP ends with passing tests, clean ruff and `reports/WPn.md`. Scripts named below are created in that WP.

| WP | Dates | Build | Pass criteria | Check |
|---|---|---|---|---|
| WP0 | 7-13 Dec | Audit, terms, checksums, prior-art differences, one-epoch benchmark | 244 patients and 488 eyes reconciled; terms confirmed by human; compute rule applied | `python scripts/audit.py` |
| **G0** | | | Human approval | |
| WP1 | 14-20 Dec | Repo, lock file, CI, contracts, stub pipeline, health and predict | Fresh clone installs; tests pass | `pytest -q` |
| WP2 | 14-20 Dec | Manifest, both experts' masks, duplicates, folds | Zero patient overlap; fold hash committed | `python scripts/make_splits.py --verify` |
| WP3 | 21-27 Dec | Localiser, crop, quality gate | Full disc inside crop on >= 95% of PAPILA eyes, both experts averaged | `python scripts/eval_localiser.py` |
| **G1** | | | Fail: one retry, disclosed as PAPILA-informed; then stop | reviewer |
| WP4 | 28 Dec-10 Jan | B1 nested CV, saved per-eye predictions, error analysis | Macro-F1 beats majority class; rerun difference reported | `python scripts/run_cv.py --config configs/b1.yaml` |
| **G2** | | | Fail: fix pipeline, do not proceed | reviewer |
| WP5 | 11-24 Jan | Segmenter, S0 | Disc Dice >= 0.90, cup Dice >= 0.75, vCDR MAE <= 0.10, valid rate >= 90%; mean over experts | `python scripts/eval_seg.py` |
| **G3** | | | Fail: one disclosed retry; then anatomy is reported negative and M1/M2 are labelled exploratory | reviewer |
| WP6 | 25 Jan-7 Feb | TTA, vCDR rules, features, uncertainty validity | Geometry tests pass; features hashed | `pytest -q tests/unit/test_anatomy.py` |
| WP7 | 8-21 Feb | B0, M1, M2, C1, R1 | All run on identical cases; fallback rate reported | `python scripts/run_cv.py --config configs/fusion.yaml` |
| **G4** | | | Claim improvement only if the 95% interval of M2 minus M1 macro-F1 excludes zero, M2 beats the 95th percentile of C1, and G3 passed. Otherwise report neutral or negative | reviewer |
| WP8 | 22-28 Feb | Calibration, referral curves, Grad-CAM, R2 | All section 6 metrics reported | `python scripts/report_reliability.py` |
| WP9 | 1-14 Mar | Bundle, real inference, UI, security, final report, demo | All tests pass; fresh-clone demo works | `pytest -q` |

**Team of four:** A data; B segmentation and uncertainty; C classification and literature; D evaluation, application and integration. Fewer people: combine roles, D's integration stays with one owner.

## 10. Risks

| Risk | Response |
|---|---|
| Segmentation fails on PAPILA | G3 rule; the visual baseline, calibration and referral still ship |
| Suspect class not separable | Report it; never relabel |
| Schedule slips | Cut R2 levels and UI polish first; never cut split integrity or gates |
| Single-site, single-camera data | State that no generalisation or clinical claim is supported |

## 11. Report format and review

```
WP / commit:
Files changed:
Commands run and raw unedited output (tail):
Each pass criterion: PASS / FAIL with evidence file
Run IDs and config hashes:
Deviations:
Not done / problems:
Questions for the human:
```
"Done" without raw output is FAIL.

**Reviewer at each gate:** fresh clone and rerun checks; diff tests, configs and splits for weakening; recompute headline metrics with separate code; confirm no PAPILA path in localiser or segmenter training lists; read the test ledger.

## 12. Start prompt for Antigravity

```
Read docs/GlaucoTrust Master Plan.md. It is the only plan. Follow section 2 exactly.
Do WP0 only. First list any contradiction, missing detail or human action needed.
Do not write model code. Finish with the section 11 report and stop.
```

## Sources

- PAPILA: https://pmc.ncbi.nlm.nih.gov/articles/PMC9184612/
- PAPILA record with licence listing: https://portalinvestigacion.um.es/documentos/668fc47cb9e7c03b01bdee0a
- G1020: https://arxiv.org/pdf/2006.09158
- REFUGE: https://arxiv.org/pdf/1910.03667
- Wundram et al., MIDL 2024: https://boris-portal.unibe.ch/server/api/core/bitstreams/46895056-d75c-4286-b358-0986bbdeaac9/content
