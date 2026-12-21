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
| **D1 — PAPILA official dataset licence confirmed** | **BLOCKED (human)** | Figshare API v1/v2 returns `license: null` vs NLM/UM `GPL 3.0+` listing; paper is `CC BY 4.0` (`reports/DATASET_PERMISSION_AUDIT.md`) |
| **D1 — REFUGE1 official download-page licence confirmed** | **BLOCKED (human)** | FAQ permits citation/publication under registration rules (owner-provided); `/Download/` gated (`403`) |
| **D1 — G1020 official host & licence confirmed (or fallback)** | **BLOCKED (human)** | Official URL `404`/`403`; no licence in `arXiv:2006.09158`; invoke §4 REFUGE1-only fallback if unavailable |
| **Datasets placed in `D:\GlaucoTrust\data\raw\`** | **BLOCKED (human)** | Empty (`0` items); awaiting D1 terms confirmation & manual download |
| **D3 — Kaggle GPU quota discrepancy (`6 h` API vs `30 h` UI)** | **BLOCKED (human)** | `env/kaggle/evidence/kaggle_quota_v2_after.json`; check UI **Settings → Quotas** & **Active Events** |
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

1. Complete **D1** human verification on official dataset pages (PAPILA Figshare/archive `LICENSE` + `.v1`/`.v2`; REFUGE1 authenticated Grand Challenge download page + masks/patient IDs; G1020 DFKI contact or formal REFUGE1-only fallback decision).
2. Manually download approved dataset(s) into `D:\GlaucoTrust\data\raw\`.
3. Resolve **D3** by verifying Kaggle UI **Settings → Quotas** and stopping any idle interactive GPU session in **Active Events**.
4. Provide explicit written authorization to begin **WP0** (minimal scope per **D7**: `scripts/audit.py`, `tests/unit/test_audit.py`, `reports/WP0.md`; SHA-256 only per **D8**; classifier FP32 benchmark + conservative `135 × (5 × t_head + 40 × t_full)` projection per **D6**; `PASS / FAIL / BLOCKED / NOT RUN` + schedule slip note per **D15**).

### Hygiene Reminders
- Consider rotating the Kaggle API token pasted earlier in chat (never saved in `D:\GlaucoTrust`).
- `annawundram/glaucoma-diagnosis-pipeline` has no `LICENSE` file — methodological reference only; do not copy code.
