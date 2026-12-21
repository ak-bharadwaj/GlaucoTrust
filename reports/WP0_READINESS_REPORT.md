# GlaucoTrust — WP0 Readiness & Unresolved Decisions Report

- **Date:** `2026-12-21` (updated after formal recording of `docs/DECISIONS.md`)
- **Workspace:** `D:\GlaucoTrust` (`branch: main`)
- **Scope:** Readiness matrix and remaining blockers. **No WP0/WP1 code written, no benchmarks run, no datasets downloaded, no Master Plan or Playbook edits.**

---

## 1. Readiness Status Matrix

| Prerequisite | Status | Evidence / Notes |
|---|---|---|
| Workspace migrated out of OneDrive to `D:\GlaucoTrust` | **READY** | Verified 21/21 SHA-256 copy; OneDrive backup intact |
| Git repo initialized with `.gitignore` & raw-evidence `.gitattributes` | **READY** | `main` branch; `POST_COMMIT_MISMATCHES=0` |
| Isolated Python 3.12.15 Kaggle GPU env (`uv`) | **READY** | `env/kaggle/ENVIRONMENT_REPORT.md` v2 (`15/15` §8 pkgs, headless OpenCV only, `uv pip check` exit `0`, Tesla T4 verified, `run_py312.sh` guard verified) |
| Wundram et al. (MIDL 2024) full-text & code prior-art review | **DONE** | `reports/PRIOR_ART_REVIEW.md` (all 16 PDF pages + public GitHub code inspected; no novelty claimed) |
| Technical decisions D2–D15 recorded in `docs/DECISIONS.md` | **RECORDED** | Approved (D4–D8, D12–D13, D15), Conditional (D2, D3), Partial (D9–D11, D14) |
| **D1 — PAPILA v2 (`10.6084/m9.figshare.14798004.v2`)** | **BLOCKED (human)** | `GPL 3.0+` (UPCT research portal & NLM Dataset Catalog; distinct from paper's `CC BY 4.0`); Figshare API `null` discrepancy retained; archive confirmation & download pending |
| **D1 — REFUGE1 (400 train / 400 offline / 400 online)** | **BLOCKED (human)** | Official `QandA/` FAQ permits research publication with citation; truthful non-anonymous registration & download pending (`REFUGE2` excluded) |
| **D1 — G1020** | **UNAVAILABLE (fallback applied)** | No verified explicit licence (`404`/`403`); third-party mirrors prohibited; **Master Plan §4 REFUGE1-only fallback applied** |
| **Datasets placed in `D:\GlaucoTrust\data\raw\`** | **BLOCKED (human)** | Empty (`0` items); awaiting PAPILA confirmation & REFUGE1 registration/download |
| **D3 — Kaggle GPU quota (`30 h` docs vs `6 h` API)** | **BLOCKED (human)** | Official docs state typical **30 h/wk**; latest API (`2026-12-21`) returns **`21600s` (6.000 h)**, **`5.624 h` remaining** (`+197.27s` since `2026-12-20`) — unresolved account-level discrepancy; 60 GPU-h threshold unchanged |
| **Separate written human authorization to start WP0** | **BLOCKED (human)** | Decision approval does **not** automatically authorize WP0 execution |
| Master Plan & Execution Playbook unmodified | **VERIFIED** | Byte-for-byte identical to baseline commit `073c93a` |

**WP0 implementation verdict:** **`NOT READY / BLOCKED`** — pending **D1** (dataset permissions & manual downloads), **D3** (Kaggle UI quota check), and separate written human authorization to start WP0.

---

## 2. Decision Routing Summary (`docs/DECISIONS.md`)

- **Approved (ready to execute once authorized):** **D4, D5, D6, D7, D8, D12, D13, D15**
- **Approved — Conditional:**
  - **D2:** REFUGE1 only (REFUGE2 excluded) — **conditional on D1**.
  - **D3:** Preserve 60 GPU-h threshold — **Kaggle UI quota discrepancy unresolved**; do not reduce runs without measured WP0 benchmark evidence.
- **Approved — Partial (sub-items deferred before specified WPs):**
  - **D9:** API `422` vs `rejected_quality` approved — **offline evaluation metric treatment pending before WP1**.
  - **D10:** Classifier defaults approved — **AMP requires separate explicit human approval**.
  - **D11:** Segmentation defaults approved — **final missing/empty/corrupt annotation edge-case rules due before WP3**.
  - **D14:** `evaluate_outer.py` → WP4; `prediction: null` + top-level referral field approved — **final complete API schema must be approved before WP1 contract testing**.
- **Blocked (NOT approved):**
  - **D1:** Official dataset licences & permitted sources (**PAPILA, REFUGE1, G1020**).

---

## 3. Remaining Sequence Before Starting WP0

1. Complete **D1** human actions: visually confirm **PAPILA v2** (`10.6084/m9.figshare.14798004.v2`, `GPL 3.0+` UPCT/NLM vs API `null`, distinct from paper `CC BY 4.0`) and **REFUGE1** (truthful non-anonymous registration, download-page terms, `400` annotated train vs `800` test mask/patient-ID check). **G1020 is recorded `UNAVAILABLE` with Master Plan §4 REFUGE1-only fallback applied**; **REFUGE2 remains excluded**.
2. Manually download **PAPILA v2** and **REFUGE1** into `D:\GlaucoTrust\data\raw\` (no third-party mirrors).
3. Resolve **D3** by verifying Kaggle UI **Settings → Quotas** (`30 h` official docs vs `6 h` API account-level discrepancy) and stopping any idle interactive GPU session in **Active Events**. Keep the 60 GPU-h threshold unchanged.
4. Provide explicit written authorization to begin **WP0** (minimal scope per **D7**: `scripts/audit.py`, `tests/unit/test_audit.py`, `reports/WP0.md`; SHA-256 only per **D8**; classifier FP32 benchmark + conservative `135 × (5 × t_head + 40 × t_full)` projection per **D6**; `PASS / FAIL / BLOCKED / NOT RUN` + schedule slip note per **D15**).

### Hygiene Reminders
- Consider rotating the Kaggle API token pasted earlier in chat (never saved in `D:\GlaucoTrust`).
- `annawundram/glaucoma-diagnosis-pipeline` has no `LICENSE` file — methodological reference only; do not copy code.
