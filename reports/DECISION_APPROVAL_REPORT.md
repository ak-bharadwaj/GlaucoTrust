# GlaucoTrust — Decision Approval & Registration Report

- **Date:** `2026-12-21`
- **Workspace:** `D:\GlaucoTrust` (`branch: main`)
- **Decision register commit:** `eb533d0d5ab682a06d0788f7487b29bdb1e7e197` (`eb533d0`)
  - Subject: `docs: record approved D1-D15 decision register and pre-WP0 research reports`
  - Files committed (`5 files changed, 533 insertions(+)`):
    - `docs/DECISIONS.md` (`167` lines)
    - `reports/DATASET_PERMISSION_AUDIT.md` (`137` lines)
    - `reports/HUMAN_DECISION_BRIEF.md` (`56` lines)
    - `reports/PRIOR_ART_REVIEW.md` (`118` lines)
    - `reports/WP0_READINESS_REPORT.md` (`55` lines)
- **Prior HEAD:** `5b28f5758a90e3239c1e281c08775925b899d6a6` (`5b28f57`)
- **WP0 authorization:** **NOT GRANTED.** Separate explicit written human authorization is required to start WP0.

---

## 1. Complete Decision Status (D1–D15)

| ID | Topic | Recorded Status | Key Condition / Deferred Action |
|---|---|---|---|
| **D1** | Official dataset licences & permitted sources | **`BLOCKED`** | **NOT approved.** Human must verify PAPILA, REFUGE1, G1020 official terms & place approved datasets in `D:\GlaucoTrust\data\raw\` |
| **D2** | REFUGE1 only (REFUGE2 excluded) | **`APPROVED — CONDITIONAL`** | **Conditional on D1.** REFUGE2 excluded. |
| **D3** | 60 GPU-hour threshold & Kaggle quota | **`APPROVED — CONDITIONAL`** | **Kaggle 6 h API vs 30 h UI discrepancy unresolved.** Do not reduce experiment runs without measured WP0 benchmark evidence. |
| **D4** | No PAPILA-informed tuning/retries at G1/G3 | **`APPROVED`** | Explicit resolution favouring §2 Rule 4 over §9 retry wording. |
| **D5** | Point vCDR = TTA mean of valid samples | **`APPROVED`** | Report B0 anatomy availability & evaluation coverage in WP7. |
| **D6** | EfficientNet-B0 classifier benchmark | **`APPROVED`** | FP32 primary; AMP separate optional comparison; `135 × (5 × t_head + 40 × t_full)`. |
| **D7** | WP0 minimal scope | **`APPROVED`** | `scripts/audit.py`, `tests/unit/test_audit.py`, `reports/WP0.md` only. |
| **D8** | SHA-256 in WP0; `pHash` deferred to WP2 | **`APPROVED`** | Follows Master Plan §9 (alignment note vs Playbook WP0 Task 4). |
| **D9** | API `422` vs `rejected_quality` distinction | **`APPROVED — PARTIAL`** | **Offline evaluation metric treatment PENDING — must be resolved before WP1.** |
| **D10** | Classifier training defaults | **`APPROVED — PARTIAL`** | **AMP requires separate explicit human approval.** |
| **D11** | Segmentation defaults + annotation logging | **`APPROVED — PARTIAL`** | **Final missing/empty/corrupt annotation edge-case rules due before WP3.** |
| **D12** | TTA/vCDR edge cases | **`APPROVED`** | `ddof=0`, linear quantiles, inclusive vertical extent, black border fill, bilinear inverse prob-map warp, threshold `0.5`. |
| **D13** | Calibration, ECE, C1 shuffle, R2 order | **`APPROVED`** | Bounded scalar NLL $T$, equal-width 10-bin ECE, patient-level paired-eye C1 shuffle, raw-image R2 before quality gate. |
| **D14** | `evaluate_outer.py` & localisation-failure response | **`APPROVED — PARTIAL`** | `evaluate_outer.py` → WP4; `prediction: null` + top-level referral field. **Final API schema must be approved before WP1 contract testing.** |
| **D15** | Schedule slippage & status labels | **`APPROVED`** | Record schedule slippage; use `PASS / FAIL / BLOCKED / NOT RUN`. |

---

## 2. Validation Evidence

All Phase 3 checks passed prior to committing `eb533d0`:

| Check | Result |
|---|---|
| All D1–D15 entries present in `docs/DECISIONS.md` | `PASS` (`DECISIONS_MISSING: []`) |
| `D1` explicitly marked `BLOCKED` (not approved) | `PASS` (`D1_MARKED_BLOCKED: True`) |
| `REFUGE2` explicitly excluded (`D2`) | `PASS` (`REFUGE2_EXCLUDED: True`) |
| `D12` `ddof=0` recorded | `PASS` (`D12_DDOF_0: True`) |
| `D6` projection `135 × (5 × t_head + 40 × t_full)` recorded | `PASS` (`D6_PROJECTION: True`) |
| Deviations from Master Plan explicitly documented | `PASS` (D4 vs §9 G1/G3 wording; D5 §1 vs §5.3; D8 §9 vs Playbook; D14 §7 referral field; D15 slip & labels) |
| `docs/GlaucoTrust Master Plan.md` unchanged vs `073c93a` | `PASS` (`17,155 B`, SHA-256 `C6E647394300E218F50857708625857E66F8916061DF829752E66D82B358819E`) |
| `GlaucoTrust_Antigravity_Execution_Playbook.md` unchanged vs `073c93a` | `PASS` (`28,973 B`, SHA-256 `E8B6B0865889CD423958BF8BACA905CD97C81F8FFABB6BA9BD1EF9CA6DA0CE43`) |
| `D:\GlaucoTrust\data\raw\` empty (no datasets downloaded) | `PASS` (`DATA_RAW_COUNT: 0`) |
| Secret scan across all 5 committed files | `PASS` (`SECRET_HITS: []`) |
| Tracked `git diff --stat` prior to commit | `PASS` (empty — zero unintended tracked modifications) |

---

## 3. Remaining Blockers Before WP0

1. **D1 (`BLOCKED` — hard blocker):** Human verification of official licences/terms for **PAPILA** (`GPL 3.0+` NLM/UM listing vs Figshare API `null`; `.v1` vs `.v2`), **REFUGE1** (authenticated download page, masks, patient IDs), and **G1020** (official DFKI host + written licence, or confirm REFUGE1-only fallback under §4), followed by manual download into `D:\GlaucoTrust\data\raw\`.
2. **D3 (quota discrepancy unresolved):** Human verification of Kaggle UI **Settings → Quotas** (6 h API vs 30 h UI) and stopping any idle interactive GPU session in **Active Events**.
3. **Separate written human authorization to start WP0.**

### Pending Sub-Items for Later WPs (Non-Blocking for WP0)
- **D9:** Offline evaluation metric treatment for rejected images — **before WP1**.
- **D14:** Final complete API response/manifest/`policy.yaml` schema — **before WP1 contract testing**.
- **D11:** Final missing/empty/corrupt annotation edge-case rules — **before WP3**.
- **D10:** Explicit AMP approval (if desired) — **before WP4** (FP32 default).

---

## 4. Restrictions & Final Git Status

- Zero datasets downloaded, zero accounts created, zero terms accepted, zero benchmarks or model training run, zero WP0/WP1 code written, Master Plan and Execution Playbook untouched.
- This report is committed immediately after `eb533d0` as a standalone docs commit so the working tree is clean (`nothing to commit, working tree clean` on `main`).
