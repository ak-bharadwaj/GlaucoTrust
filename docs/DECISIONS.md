# GlaucoTrust — Decision Register (`docs/DECISIONS.md`)

- **Date recorded:** `2026-12-21`
- **Workspace:** `D:\GlaucoTrust` (`branch: main`)
- **Governance authority:** `docs/GlaucoTrust Master Plan.md` (dated `03 December 2026`). Per Master Plan §2 Rule 10, this register records formally approved human decisions, clarifications, deviations, conditions, and deferred items.
- **Authorization scope:** **Decision recording ONLY.** Does **not** approve dataset licences (`D1` remains **`BLOCKED`**), does **not** authorize dataset downloads, and does **not** authorize starting WP0 or WP1. Separate written human authorization is required to begin WP0.

---

## Status Summary Table (D1–D15)

| ID | Title | Status | Master Plan Ref | Deviation / Clarification | Remaining Condition / Deferred Action |
|---|---|---|---|---|---|
| **D1** | Official dataset licences & permitted sources | **`APPROVED`** *(Chákṣu replaces REFUGE1 per D20)* | §2 Rule 8, §4 | Applies §4 fallback; `D20` supersedes `REFUGE1` | **PAPILA v2 `PERMITTED` (GPL 3.0); Chákṣu v2 `CC BY 4.0` (DataCite `cc-by-4.0`, `D20`); G1020 unavailable** |
| **D2** | REFUGE1 only (REFUGE2 excluded) | **`SUPERSEDED (REFUGE1 part) BY D20`** | §4, §5.1, §10 | `REFUGE1` replaced by **Chákṣu v2** (`D20`) | **`REFUGE2` remains excluded** |
| **D3** | 60 GPU-h threshold & Kaggle quota | **`APPROVED — CONDITIONAL`** | §6, §9 | None (preserves §6 60 GPU-h threshold) | **Official docs state typical 30 h/wk; API returns 6 h (`21600s`) — unresolved account-level discrepancy**; do not reduce runs without WP0 benchmark evidence |
| **D4** | No PAPILA-informed tuning or retries at G1/G3 | **`APPROVED`** *(G1 amended by `D21`; G3 unchanged)* | §2 Rule 4, §9 (G1, G3) | **Explicit approved deviation/resolution:** enforces §2 Rule 4 over §9 G1/G3 retry wording | **`D21` allows ONE disclosed PAPILA-informed retry at G1 only; D4 still strictly applies to G3** |
| **D5** | Point vCDR = TTA mean of valid samples | **`APPROVED`** | §1, §5.2, §5.3, §6 | Clarifies §1 *"single vCDR"* wording to match §5.3 | Report B0 anatomy availability & evaluation coverage in WP7 |
| **D6** | WP0 EfficientNet-B0 classifier benchmark | **`APPROVED`** | §5.1, §6, §9 | Specifies underspecified benchmark protocol | FP32 primary; AMP optional comparison only; executed in WP0 after D1 |
| **D7** | WP0 minimal file scope | **`APPROVED`** | §2 Rule 2, §8, §9 | Clarifies WP0 vs WP1 sequencing | Only `scripts/audit.py`, `tests/unit/test_audit.py`, `reports/WP0.md` in WP0; full repo/CI in WP1 |
| **D8** | SHA-256 in WP0; `pHash` deferred to WP2 | **`APPROVED`** | §4, §9 | Aligns with Master Plan §9 (deviates from Playbook WP0 Task 4) | SHA-256 in WP0; 64-bit `pHash` (`Hamming ≤ 6`) deferred to WP2 |
| **D9** | API `422` vs `rejected_quality` & offline rejection metrics | **`APPROVED`** | §5.4, §6, §7 | None for upload API; unified offline rule approved `2026-12-22` | Implement in WP1/WP4/WP7/WP8 (`rejected_no_pred`, lowest confidence `0.0`, tie-averaging only) |
| **D10** | Classifier training defaults | **`APPROVED — PARTIAL`** | §5.1, §6, §9 | Specifies underspecified defaults (`5+40`, `wd=1e-4`, `N/(3n_c)`, seed `42`) | **AMP requires separate explicit human approval** |
| **D11** | Localiser & segmenter defaults + missing/empty/corrupt annotation rules | **`APPROVED`** *(§A amended for Chákṣu v2 `STAPLE` per D20)* | §2 Rule 4, §4, §5.1, §6, §9 (WP3/WP5/G3) | Specifies Dice+BCE, padding, interp, pooled 85/15 split, Chákṣu v2 `STAPLE` §A & B/C rules | Amended `2026-12-23` per approved `D20` |
| **D12** | TTA & vCDR mathematical edge cases | **`APPROVED`** | §5.2 | Locks `ddof=0`, linear q, inclusive extent, black fill, bilinear prob warp, `0.5` | Implemented & hashed in WP6 (`n_valid >= 13/16`) |
| **D13** | Calibration, ECE, C1 shuffle & R2 order | **`APPROVED`** | §5.3, §6 | Specifies NLL scalar $T$, equal-width ECE, patient-level C1, raw R2 | Implemented in WP7 / WP8 |
| **D14** | `evaluate_outer.py` & full API/manifest/artifact/`policy.yaml` schema | **`APPROVED`** *(dataset enums amended for Chákṣu v2 per D20)* | §2 Rule 5, §4, §7, §9 | **Explicit approved refinement:** top-level `referral` object; `class_order: ["healthy", "glaucoma", "suspect"]`; `dataset_id: "papila" \| "chaksu"` | `evaluate_outer.py` assigned to WP4; schemas updated `2026-12-23` |
| **D15** | Schedule slippage & report status labels | **`APPROVED`** | §9, §11 | Logs schedule slip without altering §9 dates; adds `BLOCKED`/`NOT RUN` (Playbook §3.E) | Apply in WP0+ reports; re-baseline dates after D3 |
| **D16** | PAPILA v2 `11` `" 2.txt"` contour copies (`CRLF` vs `LF`) | **`APPROVED`** | §4, §9 (WP0/WP2) | Documents line-ending-only duplicates in official archive | Keep using original files; ignore `" 2.txt"` copies; never delete/rename raw files |
| **D17** | G0 conditional approval (WP1 authorized) | **`APPROVED`** *(REFUGE1 condition superseded by D20)* | §2 Rule 1, §9 (G0) | `REFUGE1` condition superseded by **Chákṣu v2** (`D20`) | Resolve Chákṣu mask-combination & train/val split rule before WP3 code |
| **D18** | `scikit-learn >= 1.8.0` pin (PR #32540) | **`APPROVED`** | §6, §9 (WP2) | Excludes buggy `1.6.1` `StratifiedGroupKFold(shuffle=True)` | `pyproject.toml` `>=1.8.0,<2`; lock pins `1.9.1` (`1.10.0` DLL blocked by Windows policy) |
| **D19** | Automated SIFT/RANSAC duplicate screen (NOT human review) | **`APPROVED`** | §4, §9 (WP2) | **Explicit approved deviation** from §4 human review of all `308` `pHash <= 6` pairs | **`0` flagged** (`max=4` vs locked `thr=7`); **NOT human review**; human review **PENDING** for any flagged pair |
| **D20** | Replace `REFUGE1` with **Chákṣu v2** (`CC BY 4.0`), `STAPLE` masks, Option A split | **`APPROVED`** | §2 Rule 4, §4, §5.1, §6, §9, §11, Sources | **Supersedes `REFUGE1` parts of `D2` and `D17`**; reason: `REFUGE1` publication requires email approval | **Approved `2026-12-23`:** `STAPLE` masks + pooled 85/15 camera-stratified split (`seed=42`, known Bosch `P<n>` grouped, missing patient IDs disclosed); PAPILA stays eval-only |
| **D21** | One disclosed PAPILA-informed retry for **G1 only** (fixed augmentation recipe) | **`APPROVED — EXECUTED`** | §2 Rule 4, §9 (G1) | **Amends `D4` for G1 only** (uses §9's single G1 retry); **D4 still applies to G3** | Completed: **`full_disc_in_crop_mean = 0.99385`** (`485/488`); v1 `FAIL` (`0.91701`) preserved |
| **D22** | G1 approval (`>= 0.95` met) & parallel WP4 / WP5 authorization | **`APPROVED`** | §2 Rule 1, §9 (G1, WP4, WP5) | **Explicit approved deviation:** WP4 and WP5 may run in parallel | G1 approved (`0.99385 >= 0.95`); G2 & G3 NOT approved; WP4 resumable (`135` runs, zero cuts); `D4` still applies to G3 |

---

## Detailed Decision Entries (D1–D15)

### D1 — Official Dataset Licences & Permitted Sources
- **Status:** **`BLOCKED`** *(human download/archive confirmation still pending; G1020 fallback applied)*
- **Master Plan reference:** §2 Rule 8, §4 (*"If academic use is not permitted, stop the project and re-scope"* / *"If only one of REFUGE or G1020 is usable, train on that one and record it. If neither, stop"*).
- **Evidence:** `reports/DATASET_PERMISSION_AUDIT.md`, `PMC9184612` & `PMC11024128` XML, Figshare REST API v2 (`10.6084/m9.figshare.14798004.v2` `590,857,635 B` MD5 `7d73fc5157d44b221a62ed5a4baf3779` vs `.v1` `590,846,547 B` MD5 `edc0e3ae867bf5f55053b27cbfcdd774`, both `license: null`), `https://refuge.grand-challenge.org/QandA/` (Q4/A3 & Q1/A1 verified verbatim `2026-12-21`), `https://refuge.grand-challenge.org/Rules/` (`HTTP 200`, `/Download/` & `/REFUGE2018/` `403`), `arXiv:2006.09158` (zero licence declarations; `dfki.uni-kl.de/g1020` `404`, `dfki.de/SDS-Info/G1020/` `403`), and official UPCT research portal + NLM Dataset Catalog records (`GPL 3.0+` for PAPILA, distinct from article `CC BY 4.0`).
- **Decision / Position:** **D1 remains `BLOCKED` pending human finalization/downloads.**
  - **PAPILA (`10.6084/m9.figshare.14798004.v2`):** Dataset licence recorded as **`GPL 3.0+`** (official UPCT research portal & NLM Dataset Catalog), distinct from paper's **`CC BY 4.0`** licence. Figshare API `null`-licence discrepancy is **retained**.
  - **REFUGE1:** Official FAQ (`QandA/` Q4/A3) **explicitly permits research publication with citation**; truthful, non-anonymous registration (no abbreviations) is mandatory. Distinguishes **`400` annotated training images** from **`800` test images** (`400` offline + `400` online). **User registration and download are pending.**
  - **REFUGE2:** **Excluded** (per D2).
  - **G1020:** **`UNAVAILABLE`** (no verified explicit dataset licence; third-party mirrors prohibited). **Master Plan §4 REFUGE1-only fallback applied.**
- **Remaining required actions:**
  1. Human visually confirms PAPILA v2 Figshare page / `PAPILA.zip` `LICENSE` and places approved archive in `D:\GlaucoTrust\data\raw\`.
  2. Human completes truthful non-anonymous Grand Challenge registration, inspects download-page terms, downloads REFUGE1 into `D:\GlaucoTrust\data\raw\`, and confirms exact mask availability (`400` train vs `800` test) & patient IDs.
  3. Record G1020 as excluded under §4 REFUGE1-only fallback (no mirror use).

### D2 — REFUGE1 Only (REFUGE2 Excluded)
- **Status:** **`APPROVED — CONDITIONAL`** *(conditional on D1 verification)*
- **Master Plan reference:** §4, §5.1, §10.
- **Evidence:** `arXiv:1910.03667` Table 2 (`Zeiss Visucam 500`, `Canon CR-2`, 1,200 CFPs); `arXiv:2202.08994` §2.2 (REFUGE2 adds `TOPCON TRC-NW400`, same camera as PAPILA `PMC9184612` Table 2, and cites `CC BY-NC-ND` in preprint).
- **Rationale:** Matches Master Plan cited paper, avoids inferring REFUGE2 permission from its preprint, avoids `-ND` derivative restrictions, and preserves cross-camera zero-shot evaluation on PAPILA.
- **Decision:** Use **REFUGE1 only**, strictly conditional on **D1**. **REFUGE2 is excluded.**
- **Conditions / deferred actions:** Disclose image-level 15% validation split if REFUGE1 lacks patient IDs (verify in WP0/WP2 after D1 download).

### D3 — 60 GPU-Hour Compute Threshold & Kaggle Quota
- **Status:** **`APPROVED — CONDITIONAL`** *(account-level quota discrepancy unresolved)*
- **Master Plan reference:** §6 (lines 119–120), §9 (WP0 pass criterion).
- **Evidence:** Official Kaggle docs (`https://www.kaggle.com/docs/efficient-gpu-usage`) state the typical free weekly GPU quota is **30 hours/week** (resets weekly; subject to demand/resources). By contrast, latest API check (`2026-12-21T12:57:42Z`; prior snapshot `env/kaggle/evidence/kaggle_quota_v2_after.json` was `1157.84s` used) reports `totalTimeAllowed: "21600s"` = **`6.000 h`**, `timeUsed: "1355.104.0s"` (`+197.27s`), remaining `20244.90s` = **`5.624 h`**, refresh `2026-12-26T00:00:00.000Z`, `isPayToScaleEnabled: false`.
- **Rationale:** Avoids prematurely weakening statistical power (`135 → 90` runs) before measured benchmark data exists.
- **Decision:** **Preserve the 60 GPU-hour experiment threshold.** Record the 30 h docs vs 6 h API result as an **unresolved account-level discrepancy**. Do **not** reduce experiment runs without measured WP0 benchmark evidence.
- **Conditions / deferred actions:** Human must check Kaggle UI **Settings → Quotas** and **Active Events** (and stop any idle interactive GPU session). Apply the 60 GPU-h rule only after WP0 D6 benchmark executes.

### D4 — No PAPILA-Informed Tuning or Retries at G1 / G3
- **Status:** **`APPROVED`** *(explicit approved deviation/resolution of §9 vs §2 Rule 4)*
- **Master Plan reference:** §2 Rule 4 (*"PAPILA images and masks never train or tune the localiser or segmenter"*) vs §9 G1 (*"one retry, disclosed as PAPILA-informed"*) and G3 (*"one disclosed retry"*).
- **Evidence:** Direct textual conflict flagged in `reports/WP0_READINESS_REPORT.md` and Execution Playbook §4 (WP3) & §6; `reports/PRIOR_ART_REVIEW.md` §3.
- **Rationale:** Preserves true zero-shot external segmentation evaluation on PAPILA (a key methodological separation from Wundram et al., 2024, which trained its segmenter on its target evaluation set Chákṣu).
- **Decision:** **No PAPILA-informed model tuning or performance-driven retries at G1 or G3.** Only objective bug fixes (e.g., broken coordinate inversion, preprocessing error, crash) or blind re-training tuned exclusively on external validation sets (REFUGE1 / G1020) are permitted. If G1 fails after verifying no bug → stop. If G3 fails → report anatomy negative and label M1/M2 exploratory.
- **Deferred actions:** Enforce at G1 and G3 reviewer audits.

### D5 — Point vCDR Definition (B0 and M1)
- **Status:** **`APPROVED`**
- **Master Plan reference:** §1 (line 12), §5.2, §5.3 (line 99), §6 (lines 125–128).
- **Evidence:** §5.3 specifies *"M1 inputs: 3 visual logits + TTA mean vCDR. M2 adds std, q05, q95, valid_rate."* Prior-art caveat (`reports/PRIOR_ART_REVIEW.md` Table 1): deterministic CDR matched/beat probabilistic CDR in Wundram et al.
- **Rationale:** Cleanly isolates TTA spread features (`std, q05, q95, valid_rate`) in `M2 - M1` without confounding mean denoising with spread.
- **Decision:** **Point vCDR = TTA mean of valid samples** (available when `valid_rate >= 0.80`, i.e., `n_valid >= 13/16`; otherwise `null`, never `0`).
- **Conditions / deferred actions:** Explicitly report **B0 anatomy availability and evaluation coverage** (available vs `null`/failed-localisation counts & rates) alongside identical-case comparisons in WP7.

### D6 — WP0 EfficientNet-B0 Classifier Benchmark Protocol
- **Status:** **`APPROVED`**
- **Master Plan reference:** §5.1, §6 (lines 119–120), §9 (WP0).
- **Evidence:** Tesla T4 isolated env verified in `env/kaggle/ENVIRONMENT_REPORT.md` v2 (`run_py312.sh`, `Python 3.12.15`, `torch 2.11.0+cu130`).
- **Rationale:** Matches §6's 135-run classifier scope directly without assuming unverified AMP speedups or early-stopping discounts.
- **Decision:** Benchmark **only the `timm` `efficientnet_b0` classifier** (`384×384`, batch `16`, `~390` train images = 4/5 of 488, 1 Tesla T4 via `env/kaggle/run_py312.sh`) for the 60 GPU-hour decision. **FP32 is primary; AMP (FP16) is a separate optional comparison only.** Time 1 head-only epoch (`t_head`) + 1 full-layer epoch (`t_full`), including data loading, augmentations, and peak VRAM. Conservative projection: **`135 × (5 × t_head + 40 × t_full)`** seconds ÷ 3600.
- **Deferred actions:** Execute only during authorized WP0 after D1 datasets are available.

### D7 — WP0 Minimal Scope
- **Status:** **`APPROVED`**
- **Master Plan reference:** §2 Rule 2, §8, §9 (lines 211, 215, 217).
- **Evidence:** Repo currently contains `docs/`, `env/kaggle/`, `data/`, `reports/` without `pyproject.toml`, `src/`, `scripts/`, or `tests/`.
- **Rationale:** Satisfies §2 Rule 2 and §9 WP0 test/`ruff`/report requirements without pulling WP1 work ahead of G0.
- **Decision:** WP0 minimal scope is **`scripts/audit.py`**, **`tests/unit/test_audit.py`** (synthetic unit fixtures only; never placed in `reports/`), and **`reports/WP0.md`**. Run `pytest` and `ruff` in the verified Python 3.12 environment. Defer `pyproject.toml`, `src/glaucotrust/`, stub API, and CI to WP1.
- **Deferred actions:** Full repo scaffolding and CI deferred to WP1.

### D8 — SHA-256 in WP0; `pHash` Deferred to WP2
- **Status:** **`APPROVED`** *(follows Master Plan §9; explicit alignment note vs Playbook WP0 Task 4)*
- **Master Plan reference:** §4 (line 59), §9 (WP0 `checksums`; WP2 `duplicates`).
- **Evidence:** Playbook §4 WP0 Task 4 places `pHash` in WP0, whereas sole-authority Master Plan §9 places `checksums` in WP0 and `duplicates` in WP2.
- **Rationale:** Preserves Master Plan §9 sequencing strictly as sole technical authority.
- **Decision:** Compute **SHA-256 checksums in WP0** (`scripts/audit.py`); **defer 64-bit `pHash` (`Hamming ≤ 6`) duplicate detection** and human review flagging to **WP2** (`scripts/make_splits.py`).
- **Deferred actions:** `pHash` duplicate check & human disposition deferred to WP2.

### D9 — API `422` vs `rejected_quality` & Offline Rejection Accounting
- **Status:** **`APPROVED`** (`2026-12-22`, approved verbatim from `reports/WP1_DECISION_PROPOSALS.md` at `f09d697`)
- **Master Plan reference:** §5.4 (lines 108–109), §6 (lines 135–136), §7 (lines 154, 158, 162).
- **Evidence:** Master Plan line 162 reconciles upload API only (`422 BAD_DIMENSIONS` for `< 512 px` / `> 25 MP`; `200 rejected_quality` for near-black/near-white).
- **Decision:**
  - **Upload API distinction approved:** `422 BAD_DIMENSIONS` for shorter side `< 512 px` or `> 25 MP`; `200 rejected_quality` for near-black/near-white images.
  - **Unified offline evaluation rule (clean CV `B0`/`B1`/`M1`/`M2`/`C1` and `R2` corruptions; no silent dropping):**
    1. Quality `review` eyes are kept and scored normally on their model output (forced referral applies only in referral/coverage reporting, per §5.3 & §5.4).
    2. **Quality-rejected OR localisation-failed eyes (one unified rule):**
       - Place in an explicit **`"rejected_no_pred"`** column in the confusion matrix.
       - **Never assign a predicted class** (never default to `"healthy"`).
       - Count as a **false negative for its true class** (keeping every eligible eye in the denominator for `recall`, `suspect recall`, `macro-F1`, and `balanced accuracy`).
       - **Risk-coverage & AURC ranking:** assign lowest confidence (score `0.0`, referred first / accepted last). For confidence ties (including multiple rejected/failed eyes sharing confidence `0.0`), use **tie-averaging only** (average risk across all orderings of tied samples; report tie count).
       - **Probabilistic calibration / ranking metrics (`ECE`, `Brier`, `OvR AUC`):** compute on predicted eyes only and explicitly print **`n_excluded_no_probs`** alongside every score (never impute fake probabilities).
       - Report exact counts and IDs (`n_rejected_quality`, `n_bad_dimensions`, `n_undecodable`, `n_localization_failed`) and gate-specific rates (`reject_rate`, `review_rate`, `localisation_fail_rate`). Under `R2`, report end-to-end all-eye metrics as primary.
    3. **Secondary passed-gate metrics (diagnostic only):** report alongside primary all-eye metrics (`predicted_n / total_n`), never alone.
    4. Every model (`B0`, `B1`, `M1`, `M2`, `C1`, `R1`) evaluates on the exact same eye set and rejection/failure indicator (§9 WP7).

### D10 — Classifier Training Defaults
- **Status:** **`APPROVED — PARTIAL`** *(AMP requires separate approval)*
- **Master Plan reference:** §5.1 (lines 79–80), §6, §9 (WP4).
- **Evidence:** §5.1 omits epoch inclusion (`5+40` vs `40`), patience start, `weight_decay`, LR scheduler, class-weight formula, inner-fold aggregation, AMP, and WP4 rerun definition.
- **Rationale:** Locks deterministic, reproducible defaults aligned with §5.1 localiser/segmenter `weight_decay=1e-4`.
- **Decision:** Adopt proposed classifier defaults: `5` head-only epochs (`lr=1e-3`) + up to `40` unfrozen epochs (`patience=8` starting after unfreezing); AdamW `weight_decay=1e-4`; constant LR (no scheduler); training-fold balanced class weights `N / (3 × n_c)`; select LR `{1e-4, 3e-5}` by highest mean inner macro-F1 across 4 inner folds; training seed `42` fixed across split seeds; WP4 *"rerun difference"* = re-running one fixed outer fold with seed `42` to measure numerical reproducibility delta.
- **Conditions / deferred actions:** **AMP (FP16) is NOT approved — FP32 is default; AMP requires separate written human approval** (after reviewing D6 comparison).

### D11 — Localiser & Segmenter Defaults + Missing/Empty/Corrupt Annotation Rules
- **Status:** **`APPROVED`** (`2026-12-22`, approved verbatim from `reports/WP1_DECISION_PROPOSALS.md`)
- **Master Plan reference:** §2 Rule 4, §4 (line 57), §5.1 (lines 75–78), §6 (line 136), §9 (WP5/G3).
- **Evidence:** §5.1 omits loss weighting, reduction, $\epsilon$, padding colour, interpolation modes, val split stratification, and missing/corrupt mask handling; WP3/WP5/WP6 need deterministic rules for empty/invalid predicted masks and localisation failure.
- **Decision:**
  - **Training defaults:** `0.5 × soft_Dice + 0.5 × BCE` (per-image Dice, $\epsilon = 10^{-6}$); black (`0`) letterbox padding; bilinear resize for RGB, nearest-neighbour for binary masks; dataset-stratified 15% external validation split (patient-grouped where IDs exist, disclosed if image-level). Never silently drop files or substitute all-zero masks.
  - **A. External localiser/segmenter data (`Chákṣu v2`, amended `2026-12-23` per approved `D20`; supersedes prior `REFUGE1` `{0, 128, 255}` BMP wording):**
    - Primary mask source: precomputed binary **`STAPLE`** disc and cup PNG masks from `5.0_OD_OC_Mean_Median_Majority_STAPLE/<Camera>/<Disc|Cup>/STAPLE/` (combining the five experts' annotations).
    - **Polarity, size & pairing gate (STOP on failure):** Verify exact pixel polarity/values (binary two-value mask, foreground vs background confirmed before training), exact dimension match with `1.0_Original_Fundus_Images/`, exact `1,345` image ↔ `1,345` disc mask ↔ `1,345` cup mask pairing across `Bosch` (`145`), `Forus` (`126`), and `Remidio` (`1,074`).
    - Missing mask file → exclude from train & val (`"missing_mask"`); retain row in manifest; stop for human review if any expected Chákṣu `STAPLE` mask is missing.
    - Empty disc mask → exclude from train & val (`"empty_disc_mask"`); alert human if `> 1%` of images.
    - Empty cup mask with valid disc mask → include for localiser training; flag for human review before segmenter training (`"empty_cup_mask_pending_review"`).
    - Corrupt/unreadable mask, dimension mismatch, or unexpected/ambiguous pixel values → **hard FAIL** until inspected (`"corrupt_mask"` / `"mask_dimension_mismatch"` / `"unexpected_mask_values"`).
    - Cup pixels outside disc → log `outside = area(cup - disc) / area(cup)`; keep unchanged if `<= 0.05`, flag for human review if `> 0.05` (`"gt_cup_outside_disc_review"` only if excluded by human).
  - **B. PAPILA evaluation contours (`exp1`, `exp2` — zero-shot eval ONLY):**
    - Missing contour TXT or empty/degenerate polygon (`< 3` vertices or zero rasterized area) → never exclude eye from classification CV; for S0/WP3 eval compute on available expert(s) only, record `n_eval_exp1`, `n_eval_exp2`, `n_both`, and IDs; never substitute empty masks or zero Dice.
    - Corrupt/unparseable TXT or out-of-bounds coords → **hard FAIL** in WP2 `make_splits.py --verify`; exclude only after human confirmation with file SHA-256 and parser error.
  - **C. Empty or invalid predicted masks & localisation failure (where GT annotation is good):**
    - Empty predicted mask (disc or cup empty) → **`Dice = 0`, `IoU = 0`** for the empty structure; **`vCDR` error undefined** (`n_vcdr_undefined` printed alongside MAE); counted against `valid_rate`, listed by `image_id` and reason, never dropped silently.
    - Non-empty predicted mask failing a §5.2 validity check (`outside > 0.05` or disc touching crop border) → **keep computed `Dice` and `IoU`**; **`vCDR` error undefined** (`n_vcdr_undefined` printed alongside MAE); counted against `valid_rate`, listed by `image_id` and reason, never dropped silently.
    - Localisation failure (no disc component ≥ `0.1%` of image per §5.1 line 76) → **`Dice = 0`, `IoU = 0`** (disc and cup); **`vCDR` error undefined** (`n_vcdr_undefined` printed alongside MAE); counted against `valid_rate`, listed by `image_id`, never dropped silently. In classification metrics, follows **`D9`** (`"rejected_no_pred"` column, false negative for true class).

### D12 — TTA & vCDR Mathematical Edge Cases
- **Status:** **`APPROVED`**
- **Master Plan reference:** §5.2 (lines 84–94).
- **Evidence:** §5.2 omits `ddof`, quantile method, extent inclusivity, border fill, inverse-warp method, and gamma colour space.
- **Rationale:** Ensures deterministic feature hashing and exact independent-reviewer reproducibility in WP6.
- **Decision:**
  - Population standard deviation: **`ddof=0`** over valid samples.
  - Quantiles (`q05`, `q95`): **linear interpolation** (NumPy default `method="linear"`).
  - Vertical extent: **inclusive** (`y_max - y_min + 1`).
  - Rotation border fill: **constant black (`0`)**.
  - Inverse warping: **bilinear warping on continuous probability maps**, then **threshold at `0.5`** before largest-component/outside-check/clipping per §5.2.
  - Gamma (`0.9, 1.1`): applied in `[0, 1]` RGB prior to ImageNet normalization.
  - Availability: `valid_rate = n_valid / 16 >= 0.80` (i.e., `n_valid >= 13`); otherwise `null` (never zero).
- **Deferred actions:** Implemented and tested in WP6 (`tests/unit/test_anatomy.py`).

### D13 — Calibration, ECE, C1 Shuffling & R2 Corruption Order
- **Status:** **`APPROVED`**
- **Master Plan reference:** §5.3 (lines 98–104), §6 (lines 129–137).
- **Evidence:** §5.3 and §6 omit optimizer/bounds for temperature scaling, ECE binning scheme, C1 permutation unit, and R2 ordering relative to quality gate.
- **Rationale:** Ensures leak-free negative control (C1), reproducible calibration, and realistic end-to-end robustness evaluation.
- **Decision:**
  - Temperature scaling: **bounded scalar optimization** ($T \in [0.05, 10.0]$, e.g., `scipy.optimize.minimize_scalar`) minimizing **inner-OOF NLL**, separately for fusion and visual-only paths.
  - ECE: **10 equal-width bins** over `[0, 1]`.
  - C1 control (20 permutations): **patient-level paired-eye shuffling** (preserving each patient's OD/OS pair together; shuffling valid-anatomy patients separately in train and test; leaving `null`-anatomy rows on visual-only fallback).
  - R2 robustness: apply corruptions to **raw images before quality gate** and localiser; report reject/forced-referral rates and all-eye metrics (failed localisations counted as errors).
- **Deferred actions:** Implemented in WP7 (C1) and WP8 (calibration, ECE, R2).

### D14 — `evaluate_outer.py` Placement & Complete Response / Manifest / Artifact / `policy.yaml` Schema
- **Status:** **`APPROVED`** (`2026-12-22`, approved verbatim from `reports/WP1_DECISION_PROPOSALS.md` at `f09d697`)
- **Master Plan reference:** §2 Rule 5 (line 25), §4 (lines 42–58), §5.3–§5.5, §7 (lines 146, 150–173, 183, 187, 189, 191, 193), §9.
- **Evidence:** `evaluate_outer.py` omitted from §9 table; §7 line 153 (*"prediction null, referred"*) conflicts with lines 168–169 (nesting `review_status`/`review_reasons` inside `prediction`).
- **Decision:**
  - **`scripts/evaluate_outer.py`:** assigned to **WP4** (unit-tested for append-only `reports/test_ledger.csv` integrity).
  - **Canonical `class_order`:** `["healthy", "glaucoma", "suspect"]` (index = PAPILA raw code `0, 1, 2`) **everywhere** — manifest `label_mapped`, model logits/weights, API JSON, `policy.yaml`, and bundle `manifest.json`. `"Normal"` is UI display text only.
  - **Full `POST /api/v1/predict` `200` response schema & top-level `referral` object:** Pydantic v2 validated, with `schema_version`, `request_id`, `status` (`"completed"` | `"rejected_quality"`), `quality` (`status`: `"pass"` | `"review"` | `"reject"`, `scores`, `reasons`), `localization` (`status`: `"ok"` | `"failed"` | `"not_run"`, `disc_box_xyxy`, `crop_box_xyxy`, `disc_area_fraction`, `reason`), top-level **`referral`** (`status`: `"auto"` | `"review"`, `reasons[]`: `"low_confidence"` | `"quality_review"` | `"quality_reject"` | `"anatomy_unavailable"` | `"localization_failed"`, `forced`: bool), `prediction` (`null` on localisation failure & quality reject; `class`, `probabilities`, `calibrated`, `temperature`, `path`: `"fusion"` | `"visual_only"` | `"visual_only_fallback"`), `anatomy` (`status`: `"available"` | `"unavailable"` | `"not_run"`, `vcdr_mean`, `vcdr_std`, `vcdr_tta_q05_q95`, `valid_rate`, `n_valid`, `n_total`), `artifacts`, `bundle_version`, `disclaimer`. SQLite `predictions.review_status` maps directly from `referral.status`.
  - **Unified non-`200` error envelope (`400`, `413`, `415`, `422`, `500`, `503`):** `{"request_id", "status": "error", "error": {"code", "message"}, "disclaimer"}` — never returns stack traces, filesystem paths, original filenames, or image bytes.
  - **Manifest enums (§4, amended `2026-12-23` per approved `D20`):** `dataset_id`: `"papila"` | `"chaksu"` (`"refuge1"`, `"refuge2"`, `"g1020"` fail validation); `dataset_version`: compact immutable tags (`"papila-v2"`, `"chaksu-v2"`, full DOI/MD5/SHA-256 in `data/manifests/provenance.json`); `role`: `"classification_and_seg_eval"` | `"ext_seg_train"` | `"ext_seg_val"` | `"ext_unannotated_excluded"` | `"excluded"`; `outer_fold_s11/s22/s33`: integer `0..4` for `classification_and_seg_eval`, empty string otherwise.
  - **Artifacts (`GET /api/v1/results/{id}/artifacts/{name}`):** lossless 8-bit RGBA/RGB **PNG (`image/png`)**, zero EXIF/metadata chunks, strict allowlist `{"disc", "cup", "spread", "gradcam"}`; `disc`/`cup`/`spread` in `512×512` ONH crop coordinates, `gradcam` in `384×384` classifier crop coordinates; headers `Content-Type: image/png`, `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`; `404` on `localization_failed` / `rejected_quality` or invalid names.
  - **`policy.yaml` schema:** separate YAML file checksummed in bundle `manifest.json` (temperatures stay in `calibration.json`, never duplicated), containing `policy_version`, `bundle_model_path`, `class_order`, `upload_limits`, `quality_gate` (**`review_bounds_source: "run_train_fundus_mask_p01_p99"`** — covers both outer-train CV runs and the all-PAPILA demo refit), `localization`, `anatomy`, and `referral`. Startup checks `policy.yaml` SHA-256 and `policy.class_order == manifest.class_order`.

### D15 — Schedule Slippage & Report Status Labels
- **Status:** **`APPROVED`**
- **Master Plan reference:** §9 (lines 215–229), §11 (line 248); Playbook §2 Rule 3, §3.E, §6.
- **Evidence:** Current date `2026-12-21` is past Master Plan WP0 (`7–13 Dec`) and WP1/WP2 (`14–20 Dec`).
- **Rationale:** Transparent reporting without silently editing Master Plan dates or mislabelling blocked/unrun items as `FAIL`.
- **Decision:** **Record schedule slippage explicitly** as a deviation in `reports/WP0.md` and subsequent reports (Master Plan dates left untouched until re-baselined after D3). **Use `PASS / FAIL / BLOCKED / NOT RUN` status labels** in all WP reports.
- **Deferred actions:** Re-baseline milestone dates after D3 quota verification.

### D16 — PAPILA v2 Duplicate `" 2.txt"` Contour Copies (`CRLF` vs `LF`)
- **Status:** **`APPROVED`** (`2026-12-22`, explicit human approval)
- **Master Plan reference:** §4 (Data), §9 (WP0/WP2).
- **Finding:** Inside the extracted official PAPILA v2 archive (`DOI 10.6084/m9.figshare.14798004.v2`, `PAPILA.zip` SHA-256 `15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D`), `ExpertsSegmentations/Contours/` contains `1,963` `.txt` files: all `1,952` canonical contour files (`488 × 4`) plus `11` extra `" 2.txt"` copies:
  1. `RET062OD_cup_exp2 2.txt` (orig `272 B` CRLF / dup `264 B` LF, `8` lines, `0` point diffs)
  2. `RET073OS_cup_exp2 2.txt` (orig `272 B` CRLF / dup `264 B` LF, `8` lines, `0` point diffs)
  3. `RET127OS_cup_exp2 2.txt` (orig `272 B` CRLF / dup `264 B` LF, `8` lines, `0` point diffs)
  4. `RET129OS_cup_exp2 2.txt` (orig `408 B` CRLF / dup `396 B` LF, `12` lines, `0` point diffs)
  5. `RET143OS_cup_exp2 2.txt` (orig `204 B` CRLF / dup `198 B` LF, `6` lines, `0` point diffs)
  6. `RET160OD_cup_exp2 2.txt` (orig `340 B` CRLF / dup `330 B` LF, `10` lines, `0` point diffs)
  7. `RET168OD_cup_exp2 2.txt` (orig `272 B` CRLF / dup `264 B` LF, `8` lines, `0` point diffs)
  8. `RET172OS_cup_exp2 2.txt` (orig `272 B` CRLF / dup `264 B` LF, `8` lines, `0` point diffs)
  9. `RET191OD_cup_exp2 2.txt` (orig `340 B` CRLF / dup `330 B` LF, `10` lines, `0` point diffs)
  10. `RET276OD_cup_exp2 2.txt` (orig `374 B` CRLF / dup `363 B` LF, `11` lines, `0` point diffs)
  11. `RET292OS_cup_exp1 2.txt` (orig `408 B` CRLF / dup `396 B` LF, `12` lines, `0` point diffs)
- **Verification:** On all `11/11` pairs, raw SHA-256 differs solely because the original files use `CRLF` (`\r\n`) and the `" 2.txt"` copies use `LF` (`\n`). `orig.replace(b"\r\n", b"\n") == dup` is `True` and `DIFF_LINE_COUNT = 0` on all `11/11` pairs.
- **Decision:** Keep using the **original** canonical files (without `" 2"`), ignore the `" 2.txt"` copies, and **do not delete or rename any raw file**.

### D17 — G0 Conditional Approval (WP1 Authorized)
- **Status:** **`APPROVED — CONDITIONAL`** (`2026-12-22`, explicit human decision)
- **Master Plan reference:** §2 Rule 1, §9 (G0, WP1, WP3).
- **Evidence:** `reports/WP0.md` and `reports/d6_benchmark_fp32.json` (at commit `f09d697`): PAPILA v2 `PERMITTED` under GPL 3.0 and reconciled (`244` patients / `488` eyes / `333-87-68`); `D16` approved; live Kaggle GPU quota `30.000 h/week` (`108000s`); `D6` FP32 Tesla T4 benchmark `33.47 h <= 60.0 h` → `KEEP_135_RUNS`.
- **Decision:** **G0 is APPROVED** with one mandatory recorded condition: **`REFUGE1` (`D1`/`D2`) is still pending and must be resolved before any WP3 work.** `D11` final missing/empty/corrupt annotation rules remain **`PROPOSED`** (in `reports/WP1_DECISION_PROPOSALS.md`). **WP1 only** is authorized (`repo structure, pyproject and lock file, CI, approved contracts, stub pipeline, health and predict`; no training or model code; no stub results in `reports/`).

### D18 — `scikit-learn >= 1.8.0` Pin & Lock Selection (PR #32540)
- **Status:** **`APPROVED`** (`2026-12-22`, explicit human instruction)
- **Master Plan reference:** §6 (5 outer `StratifiedGroupKFold` splits, seeds `11, 22, 33`; 4 inner folds), §9 (WP2).
- **Finding:** `scikit-learn 1.6.1` has the `StratifiedGroupKFold(shuffle=True)` bug (scikit-learn PR #32540, fixed in `1.8.0`), where `shuffle=True` broke group-index mapping and produced incorrect/non-shuffled fold assignments. The initial local WP2 fold hash generated with `1.6.1` (`2ECAB7A8FB1BD43D3A36BA631B9023F1BFE1BD1589CA756A547B3C93328ED487`) is **INVALID** and retained only in `reports/WP2.md` as history.
- **Windows Application Control constraint:** On the local Windows host, `scikit-learn==1.10.0` (the version in Kaggle's Linux lock `env/kaggle/evidence/requirements-kaggle-py312.lock`) fails to import because Windows Application Control blocks `_target_encoder_fast.pyd` (`ImportError: DLL load failed while importing _target_encoder_fast: An Application Control policy has blocked this file.`). No Windows policy was bypassed. Testing clean PyPI installs in isolated Python `3.12.15` venvs confirmed both **`scikit-learn==1.8.0`** and **`scikit-learn==1.9.1`** import cleanly on Windows and produce **identical** `StratifiedGroupKFold(shuffle=True)` assignments for seeds `11, 22, 33`.
- **Decision:** Require **`scikit-learn>=1.8.0,<2`** in `pyproject.toml`, pin **`scikit-learn==1.9.1`** in `requirements-lock.txt` (cross-platform, not blocked by Windows Application Control), and enforce a runtime version guard in `scripts/make_splits.py` that refuses to run below `1.8.0`. Regenerate WP2 folds once with seeds `11, 22, 33` using `scikit-learn==1.9.1` (without changing seeds to improve balance).

### D19 — Automated SIFT/RANSAC Duplicate Screen (Deviation from §4 Human Review)
- **Status:** **`APPROVED`** (`2026-12-22`, explicit human instruction) — **NOT human review**
- **Master Plan reference:** §4 (`pHash` duplicate candidates at `Hamming <= 6` flagged for human review), §9 (WP2).
- **Deviation:** Instead of manual human visual review of all `308` cross-patient `pHash <= 6` candidate pairs, the human approved running an automated fundus vessel-feature screen (`scripts/screen_duplicates.py`, `opencv-python-headless==5.1.0.95` from `[ml]` optional dependencies): `p1–p99` interior contrast normalization + `CLAHE(clipLimit=3.0, tileGridSize=(8,8))` on the green channel strictly inside an eroded (`4.5%` of shorter side) fundus mask, `SIFT(nfeatures=3000, contrastThreshold=0.01)`, Lowe ratio `0.75` (unique `trainIdx`), and `RANSAC estimateAffinePartial2D` (`reproj=5.0 px`, `confidence=0.995`). **This MUST NOT be recorded as human review.**
- **Pre-screen control validation (before inspecting any candidate pair):**
  - Initial run (`contrastThreshold=0.03`, no `p1–p99` stretch) **failed separation** (`min_pos=0`, `max_neg=4`, gap `-4`) because 2 dark images (`RET009OD`, `RET013OS`) yielded only `5–9` keypoints. Retained in `reports/WP2.md` as history.
  - Revised run (`p1–p99` stretch + `CLAHE clipLimit=3.0` + `contrastThreshold=0.01` + `nfeatures=3000`) achieved **clear separation** on `150` positive controls (`25` images × `6` transforms: `rotated_15deg`, `rotated_90deg`, `shifted_4pct`, `cropped_15pct`, `brightness_gamma`, `combined_jpeg_q70`) vs `200` independent random cross-patient negative controls (`100` same-laterality, `100` any-laterality, excluding all 308 candidate pairs): `pos_min=18` (`median=1860`, `max=2212`), `neg_max=4` (`median=2`, `p95=3`), gap `14 >= 10`.
  - Locked threshold from controls only: **`threshold_inliers = 7`** (`max_neg + max(3, floor(0.25 * gap))`), **`150/150` positive controls above threshold (`100%`)**, **`0/200` negative controls above threshold (`0%`)**. Safety flag added for any image with `< 50` keypoints.
- **Screening result (`308` candidate pairs):** **`flagged_count = 0`** (`0` above `7` inliers, `0` low-keypoint images; `min_kp = 2962`, `max_kp = 3001`, `median_kp = 2998`). Candidate distribution (`min=0, median=2, p95=3, max=4, mean=2.37`; `{0: 4, 2: 192, 3: 102, 4: 10}`) matches random cross-patient negative controls. Nothing was excluded or merged.
- **Limitations (must remain disclosed in reports):**
  1. **NOT human review** — satisfies automated vessel-matching screening only, not manual inspection of all `308` pairs.
  2. **Same-person contralateral eyes (OD vs OS):** different vessel trees cannot be matched by local vessel geometry.
  3. **No horizontal/mirror flip testing:** omitted intentionally to avoid false positives from mirror-symmetric OD vs OS vascular arcades across different patients.
  4. **Real multi-visit variability:** synthetic positive controls (`rotated`, `shifted`, `cropped`, `brightness/gamma`, `combined+JPEG q=70`) do not capture extreme real-world focus loss, severe cataract/media opacity, heavy cropping `> 15%`, or progressive retinal disease across visits. (`combined_jpeg_q70` dropped to `min=18` on one eye.)
  5. **Human review rule:** **Human review remains `PENDING` for any pair flagged** by this screen (none currently flagged; `0/308`). The local gitignored 308-pair HTML pages remain available at `data/manifests/duplicate_review/index.html` if manual spot-checking is desired later.

### D20 — Replace `REFUGE1` with Chákṣu v2 (`CC BY 4.0`) for External Localiser/Segmenter Training
- **Status:** **`APPROVED`** (`2026-12-23`, explicit human proposal & conditional approval pending licence check — licence verified as **`CC BY 4.0`**)
- **Reason for change:** `REFUGE1` publication requires email approval, whereas **Chákṣu IMAGE v2** is publicly hosted on Figshare under **`CC BY 4.0`** (Creative Commons Attribution 4.0 International) with no registration or email-approval gate, and includes 1,345 multi-camera images (`Remidio FoP`, `Forus 3Nethra Classic`, `Bosch handheld`) with five expert ophthalmologists' OD/OC masks.
- **Supersedes:** Explicitly **supersedes the `REFUGE1` parts of `D2` and `D17`** (and resolves the `REFUGE1` blocker in `D1`). **`REFUGE2` remains excluded** (`D2`), **`G1020` remains unavailable**, and **`G0` remains approved** (`D17`). **PAPILA still never trains or tunes the localiser or segmenter** (§2 Rule 4, `D4`).
- **Official licence & provenance check (`2026-12-23`):**
  - Associated paper: *Scientific Data* **10**, 70 (`2023-02-03`), DOI `10.1038/s41597-023-01943-4` (`PMC9898274`, `CC BY 4.0`); Author Correction *Scientific Data* **10**, 190 (`2023`), DOI `10.1038/s41597-023-02084-4` (corrects affiliation of Preeti Gupta only; does not alter data, labels, masks, or licence).
  - Official Figshare record linked by *Scientific Data*: `https://doi.org/10.6084/m9.figshare.20123135` → latest version **`10.6084/m9.figshare.20123135.v2`** (article ID `20123135`, version `2`, published `2023-02-03T18:40:12Z`, `is_public: true`, `is_embargoed: false`, `is_confidential: false`).
  - **Licence text (official DataCite DOI registry metadata for both `.v1` and `.v2`, registered by Figshare):**
    - `rights`: **`"Creative Commons Attribution 4.0 International"`**
    - `rightsIdentifier`: **`"cc-by-4.0"`** (`SPDX`)
    - `rightsUri`: **`"https://creativecommons.org/licenses/by/4.0/legalcode"`**
  - **Figshare REST API v2 discrepancy retained transparently:** `https://api.figshare.com/v2/articles/20123135/versions/1` and `/2` both return `license: {"value": null, "name": null, "url": null}` (same Figshare API quirk observed on PAPILA v2). The rendered Figshare HTML page returned HTTP `202` empty body to automated HTTP client (anti-bot gate; not bypassed). `Readme_Chaksu IMAGE Database.pdf` (3 pages) contains no conflicting licence or restriction.
  - **Archive sizes & MD5 checksums (official Figshare v2 API; total `11,334,736,197` bytes):**
    - `Readme_Chaksu IMAGE Database.pdf` (file ID `38944805`): `555,992` B, MD5 `47702fba2507bfa11f08fc6d550a7d53` (verified locally, SHA-256 `9B88F9C4D66E042E6666F04F1631FE824F44F7575C245CE76626FD029236E11F`)
    - `Train.zip` (file ID `37875672`): `8,629,271,653` B, MD5 `116970c47a89d435523f5c371b8d74a6`
    - `Test.zip` (file ID `37875687`): `2,704,908,552` B, MD5 `9fdac2596e1e884c7a19dabce1ee7339`
  - *(Note: v1 and v2 report identical file IDs, sizes, and MD5 checksums.)*
- **Every Master Plan section affected (`docs/GlaucoTrust Master Plan.md` left byte-for-byte unchanged):**
  - **§2 Rule 4 (line 24):** Unchanged rule — PAPILA images and masks still never train or tune the localiser or segmenter.
  - **§4 Data (lines 45–46, 51, 53–58):** Replaces `REFUGE` (and unavailable `G1020`) as localiser/segmenter training dataset; updates external-dataset fallback outcome; manifest `dataset_id` / `dataset_version` / multi-expert mask references need Chákṣu support (no code edited yet).
  - **§5.1 Models (lines 75, 77–78):** External training source and 15% external validation split now apply to **Chákṣu v2** (`Remidio` / `Forus` / `Bosch`), noting Chákṣu's official Train/Test split and absence/presence of patient IDs must be documented explicitly.
  - **§6 Validation and experiments (line 124, `S0`):** *"External-trained segmenter tested on PAPILA"* now evaluates the Chákṣu-trained segmenter zero-shot on PAPILA.
  - **§9 Schedule, work packages and gates (lines 218–219, 223):** WP2 manifest rows (external dataset), WP3 localiser training, and WP5 segmenter / `S0` training now use Chákṣu v2; `G1` and `G3` pass criteria and `D4` no-PAPILA-tuning rule remain unchanged.
  - **§11 Report format and review (line 256):** Reviewer check (*"confirm no PAPILA path in localiser or segmenter training lists"*) remains mandatory with Chákṣu paths only.
  - **Sources (lines 270–271):** `G1020` and `REFUGE` references supplemented by Chákṣu (`10.1038/s41597-023-01943-4`, correction `10.1038/s41597-023-02084-4`, Figshare v2 `10.6084/m9.figshare.20123135.v2`).
- **Approved mask-combination & train/validation split (`2026-12-23`, explicit human approval):**
  - **Masks:** Precomputed binary **`STAPLE`** disc and cup PNG masks from `5.0_OD_OC_Mean_Median_Majority_STAPLE/<Camera>/<Disc|Cup>/STAPLE/`.
  - **Split (Option A):** Pool official `Train` (`1,009`) + `Test` (`336`) = **`1,345`** images, split **85% train / 15% validation**, **stratified by camera** (`Bosch`, `Forus`, `Remidio`), **`seed = 42`**, with **known `Bosch` `P<n>_Image<1|2>` patient pairs grouped** in the same split. **Disclosed limitation:** patient IDs are unavailable in filenames for `Forus`, `Remidio`, and non-`P*` `Bosch` images, so those images are split at the image level.
  - **Related amendments approved same date:** `D11 §A` (Chákṣu v2 `STAPLE` mask rules) and `D14` manifest enums (`dataset_id: "papila" | "chaksu"`, `dataset_version: "papila-v2" | "chaksu-v2"`).
- **Acquisition method:** Local download cancelled (`task-1077`, ~0.3 MiB/s). Archives downloaded and verified one zip at a time on a **Kaggle CPU notebook** (`KAGGLE_API_TOKEN` env var only), extracting only `1.0_Original_Fundus_Images/` + `5.0_OD_OC_Mean_Median_Majority_STAPLE/.../STAPLE/` into a **private** Kaggle dataset (`CC-BY-4.0`).
- **Remaining documentation follow-up:** `paper/draft.md` still references `REFUGE1` (update separately when requested).

### D21 — One Disclosed PAPILA-Informed Localiser Retry for G1 Only
- **Status:** **`APPROVED`** (`2026-12-24`, explicit human approval)
- **Master Plan reference:** §9 G1 (*"Fail: one retry, disclosed as PAPILA-informed; then stop"*), amending **`D4`** for **G1 only**. **`D4` remains strictly in force for G3** (no PAPILA-informed segmenter tuning or retries at G3).
- **Baseline record preserved unchanged:** WP3 run v1 (`bharadwajakshith/glaucotrust-wp3-localizer-g1` v1, commit `d588c4c`, `localizer.safetensors` SHA-256 `6A096AB485DE8974B6B34BAB37E0FB71E0BB3850526D9A1D3C637BB3FE472277`) is recorded as **G1 `FAIL`** (`full_disc_in_crop_mean = 0.91701`, `exp1: 0.91598`, `exp2: 0.91803`, target `>= 0.95`). Its output files (`reports/wp3/localizer_train_metrics.json`, `reports/wp3/g1_eval_summary.json`, `reports/wp3/g1_eval_per_eye.csv`) remain unchanged.
- **Disclosure:** This single retry was triggered after observing the zero-shot PAPILA G1 failure (`24` empty masks + `17`/`16` under-segmented discs under cross-camera shift from Chákṣu to Topcon TRC-NW400) and is therefore **explicitly disclosed as PAPILA-informed** at the retry-decision level. **PAPILA images and masks still never train, tune hyperparameters, or select checkpoints.**
- **Fixed augmentation recipe (locked before training, implemented in `src/glaucotrust/preprocessing/augment.py`):**
  1. Horizontal flip: `p = 0.5`
  2. Rotation: uniform `[-15.0, +15.0]` degrees
  3. Scale: uniform `[0.7, 1.3]`
  4. Translation: uniform `[-0.10, +0.10]` of image width and height
     - *(Items 2–4 applied via a single inverse 2D affine transform: `BILINEAR` + black fill `(0, 0, 0)` for RGB; `NEAREST` + fill `0` for the binary mask. Masks follow every geometric transform.)*
  5. Brightness: factor uniform `[0.7, 1.3]` (±0.3)
  6. Contrast: factor uniform `[0.7, 1.3]` (±0.3)
  7. Gamma: uniform `[0.7, 1.5]` in `[0, 1]` RGB
  8. Mild hue/saturation: hue shift uniform `[-0.04, +0.04]` (±14.4°), saturation factor uniform `[0.8, 1.2]`
  9. Mild Gaussian blur: `p = 0.5`, radius `sigma` uniform `[0.2, 1.2]` px
     - *(Items 5–9 modify RGB only; masks remain untouched.)*
- **Held constant (identical to v1):**
  - Chákṣu v2 Option A split (`split_hash: 9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127`)
  - Seed `42`, `smp.Unet` (`efficientnet-b0`, `imagenet`), `0.5*soft_dice(eps=1e-6) + 0.5*bce`, `lr=3e-4`, `weight_decay=1e-4`, `batch_size=8`, `max_epochs=100`, `patience=15`, `expected_fg=255`
  - Evaluation mask threshold `0.5`, crop scale `3.0`, min disc area fraction `0.001`
- **Compute cap & hard stop rules:** Train **once** on Kaggle Tesla T4 (cap **3.0 GPU hours**), evaluate G1 **once**, save new outputs beside v1 (`localizer_d21_train_metrics.json`, `g1_d21_eval_summary.json`, `g1_d21_eval_per_eye.csv`), and report both runs side by side. **No second retry, pass or fail.** Do not self-approve G1 or start WP4.

### D22 — G1 Approval & Parallel WP4 / WP5 Fast-Track Authorization
- **Status:** **`APPROVED`** (`2026-12-24`, explicit human fast-track authorization triggered by `D21` `G1 = 0.99385 >= 0.95`)
- **Master Plan reference:** §2 Rule 1 (deviation: parallel WP4 and WP5), §9 (G1, WP4, WP5).
- **Evidence:**
  - `D21` single retry run `bharadwajakshith/glaucotrust-wp3-localizer-g1-d21` v1 (commit `313cf02d3ea32e63b46ffc5bd612efe105bbe52d`, CI `51540196503`: `success`, `config_hash` `3114AE8E13A77F507D67AD30DBADC788A5C51ADDB6DB166859C04CE158E4CA23`, `localizer_d21.safetensors` SHA-256 `36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801`).
  - `reports/wp3/g1_d21_eval_summary.json`: **`full_disc_in_crop_mean = 0.99385`** (`exp1: 0.99385`, `exp2: 0.99385`, `485/488`), `localization_failed_count = 3` (`RET055OD`, `RET093OD`, `RET268OD`), `mean_disc_dice_avg = 0.90618`. *(Raw JSON `"note"` field came verbatim from `eval_localiser.py`; disclosed explicitly as the single `D21` PAPILA-informed retry.)*
  - Baseline v1 `FAIL` (`0.91701`) remains preserved unchanged beside `D21` outputs.
- **Decisions:**
  1. **G1 is `APPROVED`** using `localizer_d21.safetensors` (SHA-256 `36A5C493...`). The 3 failed-localisation eyes (`RET055OD`, `RET093OD`, `RET268OD`) stay in all denominators as `"rejected_no_pred"` errors per `D9` / `D11 §C`.
  2. **Parallel WP4 & WP5 deviation approved:** WP4 (135-run nested CV classifier + `scripts/evaluate_outer.py`) and WP5 (Chákṣu-only 2-channel segmenter + zero-shot `S0` on PAPILA) may execute in parallel.
  3. **Resumable execution rule:** Every WP4 run saves per-run outputs and skips completed runs; zero seeds (`11, 22, 33`), folds (`5×4`), or epochs (`5+40`) may be cut; GPU quota reported after each session.
  4. **Strict remaining gates:** **`D4` still applies strictly to G3** (no PAPILA-informed segmenter tuning or retries). **Neither G2 nor G3 is pre-approved.**

### D23 — `G3 = FAIL` Accepted (No Retry) & Final-Batch WP4–WP9 Authorization
- **Status:** **`APPROVED`** (`2026-12-24`, explicit human decision)
- **Master Plan reference:** §2 Rule 1 (deviation: autonomous sequential final batch), §9 (`G2`, `G3`, `WP6`–`WP9`, `G4`), §10 (Risks).
- **Evidence:** `reports/WP5.md` and `reports/wp5/s0_eval_summary.json` (commit `925897e`, Kaggle `bharadwajakshith/glaucotrust-wp5-segmenter-s0` v1, `segmenter.safetensors` SHA-256 `F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020`): Chákṣu v2 val disc Dice `0.97621` / cup Dice `0.92058`, zero-shot PAPILA v2 `disc_dice_avg = 0.89932` (`FAIL`), `cup_dice_avg = 0.50728` (`FAIL`), `vcdr_mae_avg = 0.19105` (`FAIL`), `valid_rate = 0.99385` (`PASS`), `papila_paths_in_train_or_val = 0`. Systematic `+0.1820 / +0.1854` vCDR upward bias vs PAPILA experts (`r = 0.7755 / 0.7745`) indicates cross-dataset optic cup definition/convention shift.
- **Decisions:**
  1. **`G3 = FAIL` is accepted with NO retry (`D4` enforced).** Anatomy is reported **negative**, and `M1` / `M2` are labelled **exploratory** only.
  2. **`G4` cannot claim improvement** because `G3` failed (§9 G4 rule). The shipped demo model bundle uses **`B1`** (visual-only).
  3. **Finish WP4:** complete `s22`, run `s33`, and execute `scripts/evaluate_outer.py` **once**. **`G2` is pre-approved ONLY if `B1` macro-F1 beats the majority-class baseline** under the Master Plan `G2` rule; otherwise stop.
  4. **Autonomous final-batch deviation approved:** execute `WP6`, `WP7`, `WP8`, and `WP9` sequentially as written without intermediate approval pauses, updating `paper/draft.md` with real results (including both `G1` v1 `FAIL` and `G3` `FAIL` and the Chákṣu switch, removing `REFUGE1` plan claims).
  5. **Hard stop conditions retained:** stop immediately if `G2` fails, any test or leakage check fails, fold or split hashes change, outer-test evaluation would need rerunning, CI stays red after one fix, or anything conflicts with the Master Plan or `DECISIONS.md`.
  6. **Private weights verified (`2026-12-24`):** Kaggle `get_kernel` confirmed `isPrivate = True` for `glaucotrust-wp3-localizer-g1-d21` (`wp3_d21_out/localizer_d21.safetensors`), `glaucotrust-wp5-segmenter-s0` (`wp5_out/segmenter.safetensors`), `glaucotrust-wp4-b1-s11` (`5/5` refits), `glaucotrust-wp4-b1-s22`, and `glaucotrust-wp4-b1-s33`. No data or weights committed to Git.

### D24 — `G2` Approved (`B1` Nested CV Complete, `135/135` Runs)
- **Status:** **`APPROVED`** (`2026-12-24`, per human pre-approval in `D23` item 3)
- **Master Plan reference:** §6, §9 (`WP4`/`G2`), §11.
- **Evidence:** `reports/WP4.md`, `reports/wp4/b1_outer_eval.json`, `reports/wp4/rerun_check_s11_o0.json`, and `reports/test_ledger.csv` (row 1, single authorized outer-test evaluation via `scripts/evaluate_outer.py`).
  - Run IDs (all private Tesla T4, pinned commit `4ef1cf5382a9f467ca8b15f28d143cfaff038a20`, `fold_hash = 237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95`): `glaucotrust-wp4-b1-s11` (`45/45`, `1.5377 h`), `glaucotrust-wp4-b1-s22` (`45/45`, `1.6456 h`), `glaucotrust-wp4-b1-s33` (`45/45`, `1.5962 h`).
  - `B1` mean `macro_f1 = 0.502236` (`95%` patient-level bootstrap CI `[0.457421, 0.540779]`) > majority-class baseline (`0.270402`, class `0` healthy).
  - `D10` reproducibility rerun (`s11_o0_refit` vs rerun, `lr=1e-4`, `14` epochs): `max_abs_logit_diff = 0.001336`, `mean_abs_logit_diff = 0.000522`.
  - All `15/15` refit checkpoints verified private in Kaggle outputs (`5` per seed).
- **Decision:** **`G2` is `APPROVED`.** Most-frequently-selected LR (`1e-4`, `13/15` folds) and overall median best inner epoch (`13`) are locked for the `WP9` all-PAPILA `B1` demo refit (never scored on training data).

### D25 — Post-Hoc `vCDR` Site-Calibration Extension Protocol & Primary Method
- **Status:** **`APPROVED`** (`2026-12-27`, closing batch decision; **post-hoc, PAPILA-informed**)
- **Master Plan reference:** §2 Rule 4, §9 (`G3`), `docs/EXTENSION.md` (frozen at `88cf104` / `ffa71b1`).
- **Scope & disclosure:** Strictly **post-hoc and PAPILA-informed**; **all original main-study results and `G3 = FAIL` (`D23`) remain unchanged**. Makes **no novel-algorithm claim** (credits Kervadec et al. 2019, Bateson et al. 2020/2021, and Meng et al. 2023/2024).
- **Decision:**
  1. **Primary method:** **Frozen Chákṣu-trained segmenter plus scalar post-hoc calibration layer** (offset / linear OLS fitted from `K` target-site `vCDR` values, leaving masks unchanged).
  2. **Comparison arms only:** `cup_threshold` tuning, `number_only_decoder` fine-tuning, and supervised `mask_finetune` (upper bound) are recorded strictly as comparisons alongside the image-free **local-mean baseline** evaluated on the identical frozen patient draws (`draws_seed20261224.json`, SHA-256 `8BDAB25E070C161B0ECFF9597501D35F903A39777A61D22CABB38FC6916FD729`).
  3. **Chákṣu camera hold-out controls:** Leave-one-camera-out hold-outs (`Remidio+Forus → Bosch`, `Remidio+Bosch → Forus`) serve solely to contrast within-panel camera shift against cross-site grading-convention shift.
  4. **Unrun arms disclosed transparently:** PAPILA `number_only_decoder` (`K=10, 20, 50`) and `mask_finetune` (`K=5..50`) remain `NOT RUN` (4.0 h cap hit at draw 373 of `K=5`); no reruns or method tuning permitted.
  5. **Reliability rule retained:** `vCDR MAE <= 0.10` in **`>= 97.5%`** of patient-grouped draws; check zero-shot bias before applying small-`K` calibration.

