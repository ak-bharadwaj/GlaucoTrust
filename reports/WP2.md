# GlaucoTrust — WP2 Report (PAPILA v2 Complete; REFUGE1 Pending Before WP3)

- **Date:** `2026-12-22`
- **Status:** **`PASS` (PAPILA v2 scope)** / **`NOT RUN` (`REFUGE1` rows — mandatory before WP3 per `D1`/`D2`/`D17`)**
- **Workspace:** `D:\GlaucoTrust` (`branch: main`, base commit `eda579e`)
- **Duplicate screening notice:** The `308` cross-patient `pHash <= 6` candidate pairs were screened by an **automated SIFT/RANSAC vessel-feature screen (`D19`) — NOT human review.** `0` pairs were flagged; **human review remains `PENDING` for any flagged pair.** Nothing was excluded or merged automatically.

---

## 1. WP2 Status Summary

| Item | Status | Evidence / Note |
|---|---|---|
| `D11` approved verbatim in `docs/DECISIONS.md` | **PASS** | Approved sections A, B, C recorded (`2026-12-22`) |
| `D18` `scikit-learn >= 1.8.0` pin (PR #32540) | **PASS** | `pyproject.toml`: `scikit-learn>=1.8.0,<2`; `requirements-lock.txt`: `scikit-learn==1.9.1` (`1.10.0` DLL blocked by Windows Application Control — policy not bypassed) |
| `D19` Automated SIFT/RANSAC screen (deviation from §4 human review) | **PASS** *(automated only — NOT human review)* | Pre-screen controls separated cleanly (`min_pos=18`, `max_neg=4`, gap `14`, locked `thr=7`); `0/308` flagged (`max=4`, `min_kp=2962`) |
| `scripts/make_splits.py` `< 1.8.0` runtime guard | **PASS** | Refuses `< 1.8.0` (incl. `1.8.0rc1`) in both `build_folds()` and CLI `main()` (exit code `2`) |
| `ruff check src scripts tests tools app.py` | **PASS** | `All checks passed!` (`RUFF_EXIT=0`) |
| `pytest -q` | **PASS** | `57 passed` (`PYTEST_EXIT=0`), including 10 version-guard tests and 3 duplicate-screen calibration tests |
| PAPILA v2 manifest (19 §4 columns, 244 / 488 / 333-87-68) | **PASS** | `data/manifests/papila_manifest.csv` (gitignored), validated via `ManifestRow` |
| Expert mask rasterization (originals only per `D16`) | **PASS** | `1,952` binary PNG masks in `data/masks/papila/` (gitignored); `11` `" 2.txt"` copies ignored; `0` GT cup-outside-disc `> 0.05` |
| `pHash` duplicate check (`Hamming <= 6`) | **PASS** *(via `D19` automated screen; NOT human review)* | `308` cross-patient pairs (`0` same-patient, `0` exact SHA-256 duplicates); `0` flagged by SIFT/RANSAC screen; nothing excluded or merged |
| Human review of flagged pairs | **NOT RUN** *(0 flagged; PENDING if any flagged)* | `0` pairs above `thr=7` and `0` low-keypoint images (`< 50`) |
| Regenerated folds (seeds `11, 22, 33`, `sklearn 1.9.1`) | **PASS** | `fold_hash`: `237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95`; `--verify` `PASS`, `error_count: 0` |
| `REFUGE1` manifest rows | **NOT RUN** | Pending `D1`/`D2` (mandatory before any WP3 work per `D17`) |

---

## 2. `scikit-learn` PR #32540 Fix & Windows Policy Constraint (`D18`)

- **`scikit-learn 1.6.1`** has the `StratifiedGroupKFold(shuffle=True)` bug (PR #32540, fixed in `1.8.0`), which broke group-index shuffling and produced severely imbalanced folds.
- **Windows Application Control check (no policy bypassed):**
  - `scikit-learn==1.10.0` (used in Kaggle Linux lock `env/kaggle/evidence/requirements-kaggle-py312.lock`): **`ImportError: DLL load failed while importing _target_encoder_fast: An Application Control policy has blocked this file.`** (`EXIT=1`).
  - `scikit-learn==1.8.0`: imports cleanly (`EXIT=0`).
  - `scikit-learn==1.9.1`: imports cleanly (`EXIT=0`).
  - Synthetic verification confirmed `1.8.0` and `1.9.1` produce **identical** `StratifiedGroupKFold(shuffle=True)` assignments for seeds `11, 22, 33`.
- **Decision (`D18`):** `pyproject.toml` requires `scikit-learn>=1.8.0,<2`; `requirements-lock.txt` pins `scikit-learn==1.9.1` (with `joblib==1.6.0`, `narwhals==2.31.0`, `numpy==2.5.5`, `scipy==1.18.1`, `threadpoolctl==3.8.0`). `uv pip check`: `All installed packages are compatible` (`31` packages).

---

## 3. Fold Hashes & Verification

### INVALID Historical Fold Hash (`scikit-learn 1.6.1` — DO NOT USE)

- **Status:** **`INVALID`** *(affected by `StratifiedGroupKFold(shuffle=True)` bug, PR #32540)*
- **Old `fold_hash`:** `2ECAB7A8FB1BD43D3A36BA631B9023F1BFE1BD1589CA756A547B3C93328ED487`
- **Old outer class counts (`raw: 0 healthy / 1 glaucoma / 2 suspect`):**
  - `s11`: `[(0, 49, 98, {'0': 70, '1': 16, '2': 12}), (1, 49, 98, {'0': 62, '1': 16, '2': 20}), (2, 49, 98, {'0': 72, '1': 24, '2': 2}), (3, 48, 96, {'0': 62, '1': 22, '2': 12}), (4, 49, 98, {'0': 67, '1': 9, '2': 22})]`
  - `s22`: `[(0, 48, 96, {'0': 58, '1': 16, '2': 22}), (1, 49, 98, {'0': 69, '1': 19, '2': 10}), (2, 49, 98, {'0': 71, '1': 19, '2': 8}), (3, 49, 98, {'0': 64, '1': 18, '2': 16}), (4, 49, 98, {'0': 71, '1': 15, '2': 12})]`
  - `s33`: `[(0, 49, 98, {'0': 64, '1': 20, '2': 14}), (1, 49, 98, {'0': 70, '1': 18, '2': 10}), (2, 49, 98, {'0': 62, '1': 16, '2': 20}), (3, 48, 96, {'0': 67, '1': 15, '2': 14}), (4, 49, 98, {'0': 70, '1': 18, '2': 10})]`

### Regenerated Fold Hash (`scikit-learn 1.9.1`, seeds `11, 22, 33`, single run)

- **Status:** **`PASS`**
- **New `fold_hash`:** `237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95`
- **Cross-seed distinctness (outer fold index agreement):**
  - `s11 vs s22`: `92/488` identical fold indices
  - `s11 vs s33`: `106/488` identical fold indices
  - `s22 vs s33`: `122/488` identical fold indices

#### Outer & Inner Class Counts (`raw: 0=healthy, 1=glaucoma, 2=suspect`)

```text
sklearn_version: 1.9.1
fold_hash: 237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95
--- s11 ---
  outer 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 2: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 3: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
  outer 1: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
  outer 2: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
  outer 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
  outer 4: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
--- s22 ---
  outer 0: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
  outer 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
  outer 2: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
  outer 3: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
  outer 4: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 2: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 3: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
--- s33 ---
  outer 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 2: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 3: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
  outer 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 1: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
  outer 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 2: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 3: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
  outer 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
  outer 4: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 0: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 1: pat=49 eyes=98 classes={'0': 66, '1': 18, '2': 14}
    inner 2: pat=49 eyes=98 classes={'0': 67, '1': 17, '2': 14}
    inner 3: pat=48 eyes=96 classes={'0': 67, '1': 17, '2': 12}
```

### Raw `scripts/make_splits.py --verify` Output

```json
{
  "status": "PASS",
  "patients": 244,
  "eyes": 488,
  "class_counts_raw": {
    "0": 333,
    "1": 87,
    "2": 68
  },
  "sklearn_version": "1.9.1",
  "fold_hash": "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95",
  "error_count": 0,
  "errors": []
}
```

---

## 4. `pHash <= 6` Duplicate Candidates & Automated SIFT/RANSAC Screen (`D19` — NOT Human Review)

- **pHash candidate summary:** `308` cross-patient pairs (`0` same-patient, `185` unique images, `0` exact SHA-256 duplicates); distance counts `{2: 10, 4: 57, 6: 241}`.
- **Approved deviation (`D19`):** Automated fundus vessel-feature screen (`scripts/screen_duplicates.py`, `opencv-python-headless==5.1.0.95` from `[ml]` optional deps) run **instead of** manual human review of all `308` pairs. **This is NOT human review.** Nothing was excluded or merged automatically.
- **Method:** Downscale to `1024 px` wide → eroded interior fundus mask (`threshold=15`, largest component, holes filled, eroded `4.5%` of shorter side inward; mean interior mask fraction `0.7195`) → green channel `p1–p99` contrast stretch (outside filled with interior median) → `CLAHE(clipLimit=3.0, tileGridSize=(8,8))` → `SIFT(nfeatures=3000, contrastThreshold=0.01)` → `BFMatcher(NORM_L2)` Lowe ratio `0.75` (unique `trainIdx`) → `RANSAC estimateAffinePartial2D(reproj=5.0, maxIters=2000, confidence=0.995)`.

### 4.1 Control Validation History (Executed BEFORE Inspecting Any Candidate Pair)

- **Initial attempt (FAILED separation — kept as history):** `contrastThreshold=0.03`, `CLAHE clipLimit=2.0`, `nfeatures=2000`, no `p1–p99` stretch → **`separated: false`** (`VALIDATE_EXIT=2`, `pos_min=0`, `pos_median=329.5`, `pos_max=1351`, `neg_min=0`, `neg_median=2.0`, `neg_max=4`, `actual_gap=-4`). Cause: 2 dark images (`RET009OD`, `RET013OS`) yielded only `5–9` SIFT keypoints at `0.03`, yet jumped to `244–254` keypoints after `gamma=0.75`.
- **Revised control validation (PASSED — locked threshold before screening):** added `p1–p99` stretch, `CLAHE clipLimit=3.0`, `contrastThreshold=0.01`, `nfeatures=3000`, plus `min_keypoints_per_image=50` safety flag (`VALIDATE_EXIT=0`):
  - **Positive controls (`150` pairs = `25` distinct-patient images × `6` transforms, seed `42`):**
    - `brightness_gamma`: `min=1452, p50=1968.0, max=2212`
    - `cropped_15pct`: `min=1286, p50=1556.0, max=1680`
    - `rotated_15deg`: `min=1692, p50=2006.0, max=2136`
    - `rotated_90deg`: `min=1618, p50=1903.0, max=2050`
    - `shifted_4pct`: `min=1634, p50=1982.0, max=2104`
    - `combined_jpeg_q70`: `min=18, p50=564.0, max=1097`
    - Overall positive: `min=18, p50=1860.0, p90=2077.5, max=2212, mean=1649.04`
  - **Negative controls (`200` random different-patient pairs excluding all 308 candidates, seed `42`):**
    - `same_laterality` (`50 OD-OD`, `50 OS-OS`): `min=0, p50=2.0, p95=3.0, max=4, mean=2.23`, histogram `{0: 3, 2: 71, 3: 23, 4: 3}`
    - `any_laterality` (`100`): `min=0, p50=2.0, p95=3.0, max=4, mean=2.17`, histogram `{0: 5, 2: 70, 3: 23, 4: 2}`
    - Overall negative: `min=0, p50=2.0, p95=3.0, max=4, mean=2.20`, histogram `{0: 8, 2: 141, 3: 46, 4: 5}`
  - **Locked threshold rule (controls only):** `max_neg + max(3, floor(0.25 * (min_pos - max_neg)))` = `4 + max(3, floor(0.25 * 14))` = **`7` inliers** (`gap = 14 >= 10`, **`150/150` positive above threshold, `0/200` negative above threshold**).

### 4.2 Automated Screening Results (`308` Candidate Pairs, Locked `threshold_inliers = 7`)

- **`review_type`:** `AUTOMATED_SCREEN_NOT_HUMAN_REVIEW`
- **`total_pairs_screened`:** `308`
- **`flagged_count`:** **`0`** (`flagged_inliers_count: 0`, `flagged_low_keypoints_count: 0`)
- **Keypoint coverage across all `308` pairs:** `min_kp=2962, max_kp=3001, median_kp=2998` (every image far above `50`)
- **Overall score distribution (RANSAC inliers):** `min=0, p50=2.0, p90=3.0, p95=3.0, p99=4.0, max=4, mean=2.37`, histogram `{0: 4, 2: 192, 3: 102, 4: 10}`
- **By `pHash` Hamming distance:**
  - `d=2` (`10` pairs): `min=2, p50=3.0, max=4, mean=2.7`, histogram `{2: 4, 3: 5, 4: 1}`
  - `d=4` (`57` pairs): `min=2, p50=2.0, max=4, mean=2.456`, histogram `{2: 33, 3: 22, 4: 2}`
  - `d=6` (`241` pairs): `min=0, p50=2.0, max=4, mean=2.336`, histogram `{0: 4, 2: 155, 3: 75, 4: 7}`
- **Top 5 candidate pairs (all unflagged, `n_inliers=4`, random 4-point coincidences):**
  - `RET198OD` vs `RET253OD` (`d=2`): `inliers=4, good=16, ratio=0.25, scale=1.1231, rot=-7.81°`
  - `RET053OS` vs `RET089OS` (`d=4`): `inliers=4, good=17, ratio=0.2353, scale=1.0121, rot=3.65°`
  - `RET163OD` vs `RET244OD` (`d=4`): `inliers=4, good=12, ratio=0.3333, scale=12.0901, rot=72.14°`
  - `RET030OD` vs `RET122OD` (`d=6`): `inliers=4, good=27, ratio=0.1481, scale=1.6682, rot=-50.6°`
  - `RET030OD` vs `RET168OD` (`d=6`): `inliers=4, good=28, ratio=0.1429, scale=0.9898, rot=-14.29°`
- **Flagged HTML review page:** not generated because `flagged_count = 0`. Full local 308-pair HTML pages remain gitignored at `data/manifests/duplicate_review/index.html` for optional manual spot-checking.

### 4.3 Limitations of Automated Screen (`D19`)

- **NOT human review.** Does not replace visual inspection for borderline/clinical identity judgments.
- Cannot detect **different photos of the same person's contralateral eye** (`OD` vs `OS`).
- Does **not** test **horizontal/mirror flips** (omitted to avoid false positives across mirror-symmetric `OD`/`OS` arcades of different patients).
- Synthetic transforms do not fully replicate real multi-visit variation (severe blur, cataract progression, gaze shifts, `> 15%` cropping, progressive disease).
- Any pair flagged by this screen in the future requires **PENDING human review**.

---

## 5. Mask Audit (`D16` Originals Only)

- `rasterized_mask_count`: `1952` (`488 × 4`)
- `ignored_d16_count`: `11` (`" 2.txt"` copies ignored; originals unchanged)
- `gt_cup_outside_disc_gt_0_05_count`: `0`

---

## 6. Pending Condition Before WP3

- **`REFUGE1` (`D1`/`D2`)** remains pending and **must be resolved before any WP3 work (`D17`).**
