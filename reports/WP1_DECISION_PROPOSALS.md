# GlaucoTrust — WP1 Decision Proposals (`PROPOSED` — NOT Approved)

- **Date:** `2026-12-21`
- **Status:** **`ALL ITEMS PROPOSED — NOT APPROVED`** (documentation only; `docs/DECISIONS.md` was **NOT** edited)
- **Authority:** `docs/GlaucoTrust Master Plan.md` (dated `03 December 2026`) remains the sole technical authority.
- **Purpose:** Propose concrete, reviewable resolutions for the three pending partial decisions (`D9`, `D14`, `D11`) before WP1 contract tests / WP3 implementation. Human written approval is required before copying any item into `docs/DECISIONS.md`.
- **Governance note:** Authorized as one extra WP0 documentation file; logged as a deviation from `D7` in `reports/WP0.md`.

---

## Summary Table

| ID | Topic | Status | Master Plan Ref | Conflict with Master Plan? |
|---|---|---|---|---|
| **D9** | Offline metric treatment of quality-rejected images | **`PROPOSED`** | §5.4 (lines 108–109), §6 (lines 135–136), §7 (lines 154, 158, 162) | **No direct conflict** (underspecified); must preserve §5.4 `review` rule and §6 failed-localisation rule |
| **D14.1** | Full API response schema & error envelope | **`PROPOSED`** | §7 (lines 150–173) | **Yes — refines §7 lines 168–169** (moves referral fields out of `prediction` so `prediction: null` preserves referral) |
| **D14.2** | Top-level referral field structure | **`PROPOSED`** | §7 (lines 152–154, 166–173) | **Yes — same §7 line 153 vs lines 168–169 conflict** (already acknowledged in `D14`) |
| **D14.3** | Manifest `role` and `dataset_version` enums | **`PROPOSED`** | §4 (lines 42–58) | **No direct conflict** (underspecified); note PAPILA dual role (classification + seg eval) |
| **D14.4** | Artifact format (`disc`, `cup`, `spread`, `gradcam`) | **`PROPOSED`** | §7 (lines 146, 172, 183, 189) | **No direct conflict** (underspecified) |
| **D14.5** | `policy.yaml` schema | **`PROPOSED`** | §5.3 (lines 101–104), §5.4 (lines 108–109), §7 (lines 191, 193) | **No direct conflict** (underspecified) |
| **D11** | Missing, empty, and corrupt annotation rules | **`PROPOSED`** | §2 Rule 4, §4 (line 57), §5.1 (lines 75–78), §6 (line 136), §9 (WP5/G3) | **Potential tension** if PAPILA evaluation eyes are excluded rather than counted/reported separately |

---

## 1. D9 — Offline Metric Treatment of Quality-Rejected Images (`PROPOSED`)

### Master Plan Section
- **§5.4 Quality gate (lines 108–109):** Reject = undecodable, shorter side `< 512 px`, or mean brightness `< 10` or `> 245`. Review = Laplacian variance, brightness or contrast outside 1st–99th percentile of that run's training images inside fundus mask; *"It never removes eyes from evaluation metrics."*
- **§6 Validation and experiments (lines 135–136):** *"An eye with failed localisation counts as a classification error; report the count."*
- **§7 Application (lines 154, 158, 162):** Upload API returns `422 BAD_DIMENSIONS` for shorter side `< 512` (or `> 25 MP`), and `200 rejected_quality` for near-black/near-white images.

### Recommendation (`PROPOSED`)
Use **one unified rule** for all offline evaluation metrics (clean baseline CV `B0`/`B1`/`M1`/`M2`/`C1` and `R2` corruptions), with **no silent dropping**:
1. **Quality `review` eyes:** kept and scored normally on their model output (forced referral applies only in referral/coverage reporting, per §5.3 & §5.4).
2. **Quality-rejected OR localisation-failed eyes (one unified rule):**
   - Place the eye in an explicit **`"rejected_no_pred"`** column in the confusion matrix.
   - **Never assign a predicted class** (e.g., never default to `"healthy"`).
   - Count the eye as a **false negative for its true class** (so `recall`, `suspect recall`, `macro-F1`, and `balanced accuracy` keep every eligible eye in the denominator).
   - **Risk-coverage & AURC ranking:** assign these eyes the **lowest confidence** (score `0.0`, referred first / accepted last in coverage sweeps). For confidence ties (including multiple rejected/failed eyes sharing confidence `0.0`), use **tie-averaging only** (average risk across all orderings of tied samples; report tie count).
   - **Probabilistic calibration / ranking metrics (`ECE`, `Brier`, `OvR AUC`):** where no probability vector exists, compute on predicted eyes only and explicitly print **`n_excluded_no_probs`** alongside every score (never impute fake probabilities).
   - **Reporting:** always list exact counts and IDs (`n_rejected_quality`, `n_bad_dimensions`, `n_undecodable`, `n_localization_failed`) and gate-specific rates (`reject_rate`, `review_rate`, `localisation_fail_rate`). Under `R2`, always report end-to-end all-eye metrics as primary.
3. **Secondary passed-gate metrics (diagnostic only):** alongside primary all-eye metrics, report metrics restricted to eyes with predictions (`predicted_n / total_n`) so reviewers can separate model degradation from gate rejection. **Never** report secondary metrics alone.

*Note on `B1`/`M1`/`M2` identical cases (§9 WP7):* Every model (`B0`, `B1`, `M1`, `M2`, `C1`, `R1`) must evaluate on the **exact same eye set** and rejection/failure indicator.

### Alternative
**Exclude quality-rejected eyes from classification/calibration metrics** and report `reject_rate` separately (scoring macro-F1, ECE, Brier, and AUC only on the remaining accepted eyes).

### Trade-off
- **Recommendation (unified `"rejected_no_pred"` + lowest-confidence `0.0` ranking):** Prevents "gaming" metrics under heavy R2 blur/brightness/JPEG corruptions by rejecting hard images, aligns quality rejection with §6's failed-localisation error rule, avoids faking a predicted class, and transparently surfaces `0.0`-confidence ties in risk-coverage/AURC. Downside: requires printing `n_excluded_no_probs` alongside `ECE`/`Brier`/`OvR AUC`.
- **Alternative (exclude rejects from all metrics):** Cleaner probability math (no missing probability vectors or tie handling), but allows aggressive rejection to hide catastrophic R2 failures unless readers carefully inspect `reject_rate` alongside every table.

### Conflicts with Master Plan
- **No direct conflict** — Master Plan §5.4 leaves offline `reject` metric treatment unspecified (only specifies `review` never removes eyes and §6 failed localisation counts as an error). The `"rejected_no_pred"` column keeps raw class confusion counts undistorted.

---

## 2. D14 — Complete API Schema, Referral Field, Manifest Enums, Artifacts & `policy.yaml` (`PROPOSED`)

*(Note: `scripts/evaluate_outer.py` placement in WP4 is already approved in `docs/DECISIONS.md` `D14`. Below are proposals ONLY for the pending WP1 schema items.)*

### 2.1 & 2.2 Full API Response Schema & Top-Level Referral Field (`PROPOSED`)

#### Master Plan Section
- **§7 Application (lines 150–173):** Defines status codes (`200 completed`, `200 rejected_quality`, `400 INVALID_IMAGE`, `413 FILE_TOO_LARGE`, `415 UNSUPPORTED_TYPE`, `422 BAD_DIMENSIONS`, `503 BUSY / MODEL_UNAVAILABLE`, `500 INTERNAL`) and example JSON response where `review_status` and `review_reasons` are nested inside `prediction` — which conflicts with line 153 (*"Localisation failure (prediction null, referred)"*) and line 154 (*"Quality reject (prediction null)"*).

#### Recommendation (`PROPOSED`)
Move referral out of `prediction` into a dedicated **top-level `referral` object**, present on **every** `200` response (including when `prediction` is `null`), validated by a Pydantic v2 schema:

```json
{
  "schema_version": "1.0.0",
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "quality": {
    "status": "pass",
    "scores": {
      "width_px": 2124,
      "height_px": 2056,
      "mean_brightness": 112.4,
      "contrast_std": 38.1,
      "laplacian_var": 245.7
    },
    "reasons": []
  },
  "localization": {
    "status": "ok",
    "disc_box_xyxy": [1210, 810, 1520, 1125],
    "crop_box_xyxy": [890, 490, 1840, 1440],
    "disc_area_fraction": 0.018,
    "reason": null
  },
  "referral": {
    "status": "auto",
    "reasons": [],
    "forced": false
  },
  "prediction": {
    "class": "healthy",
    "probabilities": {
      "healthy": 0.81,
      "glaucoma": 0.05,
      "suspect": 0.14
    },
    "calibrated": true,
    "temperature": 1.24,
    "path": "fusion"
  },
  "anatomy": {
    "status": "available",
    "vcdr_mean": 0.42,
    "vcdr_std": 0.03,
    "vcdr_tta_q05_q95": [0.37, 0.47],
    "valid_rate": 0.9375,
    "n_valid": 15,
    "n_total": 16
  },
  "artifacts": {
    "disc": "/api/v1/results/550e8400-e29b-41d4-a716-446655440000/artifacts/disc",
    "cup": "/api/v1/results/550e8400-e29b-41d4-a716-446655440000/artifacts/cup",
    "spread": "/api/v1/results/550e8400-e29b-41d4-a716-446655440000/artifacts/spread",
    "gradcam": "/api/v1/results/550e8400-e29b-41d4-a716-446655440000/artifacts/gradcam"
  },
  "bundle_version": "0.0.0-stub",
  "disclaimer": "Research prototype; not a clinical diagnosis."
}
```

**Canonical enums for `200` responses:**
- `status`: `"completed"` | `"rejected_quality"`
- `quality.status`: `"pass"` | `"review"` | `"reject"`
- `localization.status`: `"ok"` | `"failed"` | `"not_run"` (for `rejected_quality`)
- `referral.status`: `"auto"` | `"review"`
- `referral.reasons[]`: `"low_confidence"` | `"quality_review"` | `"quality_reject"` | `"anatomy_unavailable"` | `"localization_failed"`
- `prediction.class`: `"healthy"` | `"glaucoma"` | `"suspect"` — matches canonical `class_order: ["healthy", "glaucoma", "suspect"]` (index equals PAPILA raw code: `0 = healthy`, `1 = glaucoma`, `2 = suspect`). `"Normal"` is UI display text only.
- `prediction.path`: `"fusion"` | `"visual_only"` | `"visual_only_fallback"`
- `anatomy.status`: `"available"` | `"unavailable"` | `"not_run"`

**State matrix for `200` responses:**
| Case | `status` | `quality.status` | `localization.status` | `referral.status` | `referral.forced` | `prediction` | `anatomy` | `artifacts` |
|---|---|---|---|---|---|---|---|---|
| Normal fusion auto | `completed` | `pass` | `ok` | `auto` | `false` | populated (`fusion`) | `available` | all 4 URLs |
| Threshold referral | `completed` | `pass` | `ok` | `review` (`low_confidence`) | `false` | populated | `available` | all 4 URLs |
| Quality review (forced) | `completed` | `review` | `ok` | `review` (`quality_review`) | `true` | populated | `available`/`unavailable` | available URLs |
| Anatomy fallback (forced) | `completed` | `pass`/`review` | `ok` | `review` (`anatomy_unavailable`) | `true` | populated (`visual_only_fallback`) | `unavailable` (all numeric `null`) | `{disc?, cup?, spread?, gradcam}` |
| Localisation failure | `completed` | `pass`/`review` | `failed` | `review` (`localization_failed`) | `true` | **`null`** | `not_run` (numeric `null`) | `{}` |
| Quality reject | `rejected_quality` | `reject` | `not_run` | `review` (`quality_reject`) | `true` | **`null`** | `not_run` (numeric `null`) | `{}` |

**Unified error envelope for non-200 responses (`400`, `413`, `415`, `422`, `500`, `503`):**
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "error",
  "error": {
    "code": "BAD_DIMENSIONS",
    "message": "Image shorter side must be >= 512 px and total pixels <= 25 MP."
  },
  "disclaimer": "Research prototype; not a clinical diagnosis."
}
```
No stack trace, no filesystem path, no original filename, no image bytes ever returned.

*(SQLite `predictions` table alignment: `review_status` maps directly from `referral.status`.)*

#### Alternative
Place two **flat** top-level fields `review_status` and `review_reasons` (no nested `referral` wrapper) and omit `localization` / `schema_version` / `scores` from the response JSON.

#### Trade-off
- **Recommendation (`referral` object + `localization` + `schema_version`):** Cleaner Pydantic contract, groups referral state + `forced` flag coherently, explicitly distinguishes threshold referrals from forced referrals (§5.3 line 104), and surfaces localisation failure cleanly. Slightly larger diff from the §7 sketch.
- **Alternative (flat top-level fields):** Minimal change from §7 JSON keys, but lacks explicit `forced` flag, `localization.status`, and `schema_version` (making contract evolution and audit debugging harder).

#### Conflicts with Master Plan
- **YES (explicitly acknowledged in `docs/DECISIONS.md` `D14`):** Master Plan §7 lines 168–169 nest `review_status` / `review_reasons` inside `prediction`, which breaks lines 153–154 when `prediction` is `null`. Moving referral to top level resolves that internal contradiction.
- **Naming alignment:** Master Plan §1 says `"Normal, Glaucoma Suspect or Glaucoma"` while §4 defines PAPILA raw codes `0 healthy, 1 glaucoma, 2 suspect`. **Proposed canonical rule:** use `class_order: ["healthy", "glaucoma", "suspect"]` (index = PAPILA raw code) **everywhere** — manifest `label_mapped`, model logits/weights, API JSON, `policy.yaml`, and bundle `manifest.json`. Use `"Normal"` as **UI display text only**.

---

### 2.3 Manifest `role` and `dataset_version` Values (`PROPOSED`)

#### Master Plan Section
- **§4 Data (lines 42–58):** 19-column manifest (`image_id, dataset_id, dataset_version, patient_id, eye, label_raw, label_mapped, image_path, sha256, phash, disc_mask_exp1, cup_mask_exp1, disc_mask_exp2, cup_mask_exp2, role, outer_fold_s11, outer_fold_s22, outer_fold_s33, exclude_reason`).

#### Recommendation (`PROPOSED`)
- **`dataset_id`:** `"papila"` | `"refuge1"` *(reserved/excluded values `"g1020"`, `"refuge2"` must fail manifest validation in WP2 if present as active rows).*
- **`dataset_version`:** immutable exact release tag (never `"latest"`):
  - `"papila_v2_doi_10.6084/m9.figshare.14798004.v2"` (or compact canonical `"papila-v2"`, mapped in provenance README to exact DOI/MD5) — **recommend compact `"papila-v2"` and `"refuge1-miccai2018"`** (plus recording full DOI/MD5/archive SHA-256 in `data/manifests/provenance.json`).
- **`role`:**
  - `"classification_and_seg_eval"` — **PAPILA** eyes (used for nested-CV classification AND zero-shot S0 segmentation/localiser evaluation; **never** localiser/segmenter training/tuning per §2 Rule 4).
  - `"ext_seg_train"` — **REFUGE1** annotated images assigned to the 85% external localiser/segmenter training split.
  - `"ext_seg_val"` — **REFUGE1** annotated images assigned to the 15% external localiser/segmenter validation split (§5.1 line 78).
  - `"ext_unannotated_excluded"` — **REFUGE1** test images lacking public disc/cup masks (kept in manifest for auditability if downloaded; excluded from training/val via `exclude_reason="missing_public_mask"`).
  - `"excluded"` — any row excluded from ALL tasks (must have non-empty `exclude_reason`, e.g., duplicate confirmed by human, corrupt image, corrupt mask).
- **`outer_fold_s11`, `outer_fold_s22`, `outer_fold_s33`:** integer `0..4` for `classification_and_seg_eval` rows; empty string `""` for external/excluded rows.

#### Alternative
Use simpler `role` values (`"train"`, `"val"`, `"test"`, `"excluded"`).

#### Trade-off
- **Recommendation (explicit domain-separated roles):** Makes it trivially auditable in code and CI (e.g., `assert all(r.dataset_id != "papila" for r in seg_train_rows)` AND `assert all(r.role == "ext_seg_train" for r in seg_train_rows)`), directly encoding §2 Rule 4 and preventing accidental PAPILA leakage. Slightly longer enum names.
- **Alternative (generic `train`/`val`/`test`):** Shorter strings, but conflates PAPILA classification folds with external segmentation train/val splits — higher risk of accidental leakage bugs.

#### Conflicts with Master Plan
- **No direct conflict** — Master Plan §4 names the columns without enumerating allowed string values.

---

### 2.4 Artifact Format (`disc`, `cup`, `spread`, `gradcam`) (`PROPOSED`)

#### Master Plan Section
- **§7 Application (lines 146, 172, 183, 189):** `GET /api/v1/results/{id}/artifacts/{name}` serves *only* `disc`, `cup`, `spread`, `gradcam`; re-encoded, generated names, deleted after 24 hours, no original filenames in logs.

#### Recommendation (`PROPOSED`)
- **Format:** **PNG (`image/png`)**, 8-bit **RGBA** (or RGB with baked fundus/crop overlay), lossless compression, **zero EXIF/metadata chunks** (stripped via Pillow re-encode).
- **Allowlist:** strict exact match `name in {"disc", "cup", "spread", "gradcam"}` (any other name or path traversal → `404` or `400`).
- **Coordinate frame & content:**
  - `disc`: `512 × 512` ONH crop RGB image overlaid with semi-transparent disc contour/fill from the canonical/mean-probability mask (`threshold=0.5`, matching D12), PNG.
  - `cup`: `512 × 512` ONH crop RGB image overlaid with semi-transparent cup contour/fill (clipped to disc per §5.2), PNG.
  - `spread`: `512 × 512` ONH crop RGB image overlaid with pixel-wise TTA disagreement / foreground probability variance heatmap (`K=16` samples, fixed colormap + legend metadata in UI, not baked text), PNG.
  - `gradcam`: `384 × 384` classifier ONH crop RGB image overlaid with `conv_head` Grad-CAM heatmap for the displayed class visual logit (§5.5; alpha-blended `jet`/`inferno` — recommend perceptually uniform `magma`/`viridis` or `inferno` for accessibility).
- **Security headers:** `Content-Type: image/png`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`.
- **Availability:** On `localization_failed` or `rejected_quality`, `artifacts` is `{}` and artifact endpoint returns `404`. On `anatomy_unavailable` fallback, `gradcam` is still served; `disc`/`cup`/`spread` are served only if raw masks exist for visual inspection (else omitted from `artifacts` and return `404`).

#### Alternative
Serve **raw single-channel binary/float masks** (`disc`, `cup` as `L`-mode PNG, `spread` and `gradcam` as grayscale heatmaps) and render overlays client-side in HTML5 `<canvas>`.

#### Trade-off
- **Recommendation (server-rendered RGBA/RGB PNG overlays):** Works identically everywhere (browser `<img>`, curl, saved report bundle, independent reviewer inspection) with minimal JS and zero coordinate-alignment bugs between client and server. Downside: overlays are pre-baked (cannot toggle opacity dynamically in UI without requesting a separate raw mask).
- **Alternative (raw masks + client-side canvas):** Allows interactive opacity/toggle sliders, but duplicates rendering logic in JS and requires shipping extra crop background images + alignment metadata.

#### Conflicts with Master Plan
- **No direct conflict** — Master Plan §7 does not prescribe PNG encoding, overlay vs raw mask, or dimensions.

---

### 2.5 `policy.yaml` Schema (`PROPOSED`)

#### Master Plan Section
- **§5.3 (lines 101–104):** Separate temperature and threshold for fusion vs visual-only; threshold = 20th percentile of calibrated max prob (target 80% coverage); forced referral on `quality == "review"` or `anatomy == "unavailable"`.
- **§5.4 (lines 108–109):** Reject bounds (`< 512 px`, mean brightness `< 10` or `> 245`); review bounds (1st–99th percentile of training images inside fundus mask).
- **§7 (lines 191, 193):** `policy.yaml` included in versioned model bundle, checksummed in `manifest.json`.

#### Recommendation (`PROPOSED`)
```yaml
policy_version: "1.0.0"
bundle_model_path: "B1" # "M2" only if G4 passed; else "B1" (§7 line 193)
class_order: ["healthy", "glaucoma", "suspect"] # index = PAPILA raw code (0, 1, 2); must match manifest.json exactly

upload_limits:
  max_file_bytes: 10485760          # 10 MB (§7 line 156)
  allowed_mime_types: ["image/jpeg", "image/png"] # checked by content (§7 line 157)
  min_short_side_px: 512            # §5.4 / §7 line 158
  max_total_pixels: 25000000        # 25 MP (§7 line 158)

quality_gate:
  reject_mean_brightness_min: 10.0  # §5.4
  reject_mean_brightness_max: 245.0 # §5.4
  review_bounds_source: "run_train_fundus_mask_p01_p99" # 1st–99th pct of training images of the run that built this bundle (covers outer-train CV runs AND all-PAPILA demo refit per §5.4 & §7 line 193)
  laplacian_var_p01: null           # populated when bundle is built
  laplacian_var_p99: null
  brightness_p01: null
  brightness_p99: null
  contrast_p01: null
  contrast_p99: null

localization:
  min_disc_area_fraction: 0.001     # 0.1% (§5.1 line 76)
  crop_scale: 3.0                   # 3x larger disc bbox dim (§5.1 line 76)

anatomy:
  tta_k: 16                         # §5.2
  outside_cup_max_fraction: 0.05    # §5.2
  min_valid_rate: 0.80              # §5.2 (n_valid >= 13/16)

referral:
  target_coverage: 0.80             # §5.3 (20th percentile)
  fusion_max_prob_threshold: null   # populated from cross-fitted inner predictions
  visual_only_max_prob_threshold: null
  forced_referral_conditions:
    - "quality_review"
    - "quality_reject"
    - "anatomy_unavailable"
    - "localization_failed"
```

*(Note: `temperature` values live in `calibration.json` per §7 line 191 — do **not** duplicate them inside `policy.yaml` to avoid drift! Startup validates `policy.yaml` SHA-256 against `manifest.json` and enforces `policy.class_order == manifest.class_order`.)*

#### Alternative
Merge `policy.yaml`, `calibration.json`, and `fusion.json` into a single `bundle_config.json`.

#### Trade-off
- **Recommendation (keep `policy.yaml` separate and typed with Pydantic):** Matches Master Plan §7 line 191 literally (`manifest.json`, `localizer.safetensors`, `segmenter.safetensors`, `classifier.safetensors`, `fusion.json`, `calibration.json`, `policy.yaml`) and keeps human-readable operational thresholds distinct from fitted statistical parameters.
- **Alternative (merged `bundle_config.json`):** Single file to checksum/load, but **contradicts §7 line 191 bundle layout** and mixes fitted parameters with static policy thresholds.

#### Conflicts with Master Plan
- **No direct conflict** with `policy.yaml` itself. Keeping `calibration.json` and `policy.yaml` separate preserves §7 line 191 verbatim.

---

## 3. D11 — Final Rules for Missing, Empty, and Corrupt Annotations (`PROPOSED`)

### Master Plan Section
- **§2 Rule 4 (line 24):** PAPILA images and masks never train or tune the localiser or segmenter.
- **§4 Data (line 57):** Manifest includes `exclude_reason`.
- **§5.1 Models (lines 75–78):** Ground-truth discs used for segmenter training crops (scale 2.5–3.5, shift up to 10% disc diameter); 15% external val split.
- **§6 Validation (line 136):** Failed localisation counts as a classification error; report the count.
- **§9 WP5 / G3 (line 223):** Disc Dice ≥ 0.90, cup Dice ≥ 0.75, vCDR MAE ≤ 0.10, valid rate ≥ 90%; mean over experts.

### Recommendation (`PROPOSED`)
Handle **external training/validation data (`REFUGE1`)** and **PAPILA evaluation contours** with explicit, audited rules — **never silently drop files and never substitute all-zero masks**:

#### A. External Localiser / Segmenter Data (`REFUGE1`)
| Defect Type | Rule | `exclude_reason` | Counted Where |
|---|---|---|---|
| **Missing mask file** (e.g., REFUGE1 `offline_test`/`online_test` without public masks, or missing train mask) | Exclude from localiser/segmenter train & val; retain row in manifest for provenance. | `"missing_public_mask"` (expected test subsets) or `"missing_train_mask"` (unexpected defect — triggers audit review) | Reported in WP2/WP3/WP5 data accounting table (`n_excluded_by_reason`). |
| **Empty disc mask** (zero foreground disc pixels after reading mask) | **Exclude** from localiser/segmenter train & val (cannot define GT disc crop bbox or scale 2.5–3.5!). Never substitute zeros. | `"empty_disc_mask"` | Reported explicitly; alert human if `> 1%` of training images. |
| **Empty cup mask with valid disc mask** (rare healthy eye / annotator omission) | **Include** for localiser training (disc is valid). **Flag for human inspection** before segmenter training: exclude from segmenter train/val unless human confirms true zero-cup anatomy (cannot compute valid vCDR ratio or non-empty cup Dice). | `"empty_cup_mask_pending_review"` | Reported explicitly; never silently coerced. |
| **Corrupt / unreadable mask, wrong dimensions (`W×H != image`), or unexpected pixel values** (e.g., REFUGE1 BMP values outside `{0, 128, 255}`) | **Hard FAIL in WP2 manifest build** until inspected. Exclude only after human disposition (never auto-threshold unknown grayscale values!). | `"corrupt_mask"` / `"mask_dimension_mismatch"` / `"unexpected_mask_values"` | Listed individually by `image_id` in WP2/WP3/WP5 reports. |
| **Cup pixels outside disc** (minor GT annotation quirk) | Log percentage `outside = area(cup - disc) / area(cup)` for every GT mask; keep unchanged for **training/eval fidelity** if `<= 0.05`, flag for human review if `> 0.05` (do **not** silently alter GT labels!). | `"gt_cup_outside_disc_review"` (only if human excludes) | Reported in annotation audit table. |

#### B. PAPILA Evaluation Contours (`exp1`, `exp2` — zero-shot eval ONLY)
| Defect Type | Rule | Effect on Metrics |
|---|---|---|
| **Missing contour TXT** (e.g., one expert missing disc/cup for an eye) | **Never** exclude eye from classification CV (`B1`/`M1`/`M2`). For **S0 segmentation / WP3 localiser eval**: compute metrics on available expert(s) only, record `n_eval_exp1`, `n_eval_exp2`, and `missing_contour_ids` explicitly; **never** substitute an empty mask or zero Dice! | Explicit coverage denominator printed beside every expert metric and mean-over-experts. |
| **Empty / degenerate polygon** (`< 3` vertices or zero rasterized area) | Same as missing contour for segmentation metrics (`n_excluded_seg_eval` logged with `image_id`, `expert`, `structure`); never zero-fill. | Listed by `image_id` in WP3/WP5 reports. |
| **Corrupt / unparseable TXT or out-of-bounds coords** | **Hard FAIL** in WP2 `make_splits.py --verify` so parser bugs are caught immediately (not silently dropped). Exclude only after human confirmation that the raw source file itself is corrupt. | Logged with exact file SHA-256 and parser error. |

#### C. Empty or Invalid Predicted Masks & Localisation Failure (Where Annotation Is Good)
| Prediction Defect (Good GT) | Dice & IoU | vCDR Error | `valid_rate` & Accounting |
|---|---|---|---|
| **Empty predicted mask** (disc or cup empty) | **`Dice = 0`, `IoU = 0`** for the empty structure (never skipped). | **Undefined** (excluded from vCDR MAE; **never** zero-filled or imputed). Print `n_vcdr_undefined` alongside MAE. | **Counted against `valid_rate`**, counted and listed individually by `image_id` and failure reason. **Never dropped silently.** |
| **Non-empty predicted mask failing a §5.2 validity check** (`outside > 0.05` or disc touching crop border) | **Keep computed `Dice` and `IoU`** (do NOT overwrite with `0`). | **Undefined** (excluded from vCDR MAE; **never** zero-filled or imputed). Print `n_vcdr_undefined` alongside MAE. | **Counted against `valid_rate`**, counted and listed individually by `image_id` and failure reason. **Never dropped silently.** |
| **Localisation failure** (no disc component ≥ `0.1%` of image per §5.1 line 76) | **`Dice = 0`, `IoU = 0`** (disc and cup; full-disc-in-crop = fail for WP3/G1). | **Undefined** (excluded from vCDR MAE; **never** zero-filled or imputed). Print `n_vcdr_undefined` alongside MAE. | **Counted against `valid_rate`**, counted and listed individually by `image_id`. **Never dropped silently.** In classification metrics, follows D9 (`"rejected_no_pred"` column, false negative for true class). |

#### Alternative
Skip/drop any image with missing, empty, or corrupt masks silently during `Dataset.__getitem__` / preprocessing, and use all-zero fallback masks where one expert contour is missing.

#### Trade-off
- **Recommendation (explicit `exclude_reason` + hard-fail on corrupt files + never zero-fill):** Guarantees auditability, catches parser bugs immediately instead of masking them as "corrupt data", prevents undefined GT disc bounding boxes in §5.1, and prevents zero-filled masks from distorting Dice/vCDR MAE. Downside: requires one-time human triage if any raw source file is genuinely malformed.
- **Alternative (silent drop / zero-fill):** Avoids pausing pipeline runs on unexpected files, **but hides data defects and parser bugs** and systematically biases segmentation metrics downward (if zero-filled) or upward (if hard samples are silently dropped).

#### Conflicts with Master Plan
- **Potential tension flagged:** Master Plan §9 WP3 (*"≥95% of PAPILA eyes, both experts averaged"*) and WP5 (*"mean over experts"*) assume all 488 eyes have both experts' contours. If the real PAPILA v2 archive has any missing/degenerate contour, averaging only available experts reduces the effective `N` for that expert — therefore **every WP3/WP5 report must print exact `N_exp1`, `N_exp2`, and `N_both` alongside the headline average**, and if any eye is missing a contour, confirm with the human before claiming G1/G3 PASS.

---

## Next Action Required from Human (NOT Urgent for WP0)
1. Review each **`PROPOSED`** item above before authorizing **WP1** (`D9`, `D14`) and before **WP3** (`D11`).
2. Confirm acceptance of canonical `class_order: ["healthy", "glaucoma", "suspect"]` (index = PAPILA raw code; `"Normal"` UI display text only).
3. Only after written human approval should any approved text be moved into `docs/DECISIONS.md`.
