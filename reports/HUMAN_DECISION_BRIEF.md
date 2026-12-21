# GlaucoTrust — Consolidated Human Decision Brief (Recorded)

- **Date:** `2026-12-21`
- **Revision:** v3 — reflects formal human decision package recorded in `docs/DECISIONS.md`.
- **Workspace:** `D:\GlaucoTrust` (`branch: main`)
- **Governance status:** Decisions D2–D15 recorded as **APPROVED**, **APPROVED — CONDITIONAL**, or **APPROVED — PARTIAL** as listed below. **D1 remains `BLOCKED` (NOT approved).** Master Plan and Execution Playbook remain byte-for-byte unchanged.
- **WP0 authorization:** **NOT YET GRANTED.** Separate written human authorization is required to begin WP0 after blockers are resolved.

---

## Status Categories

- **Approved (unconditional within Master Plan):** **D4, D5, D6, D7, D8, D12, D13, D15**
- **Approved — Conditional (external verification still pending):** **D2** (conditional on D1), **D3** (quota discrepancy unresolved; do not reduce runs without benchmark)
- **Approved — Partial (sub-items pending before specified WP):** **D9** (offline treatment pending before WP1), **D10** (AMP requires separate approval), **D11** (final annotation edge-case rules before WP3), **D14** (final API schema approved before WP1 contract tests)
- **Blocked (NOT approved):** **D1** (PAPILA, REFUGE1, G1020 permission verification requires human action)

---

## Decision Status Summary (D1–D15)

| ID | Decision Topic | Recorded Status | Conditions / Deferred Actions |
|---|---|---|---|
| **D1** | Official dataset licences & permitted sources | **`BLOCKED`** | **PAPILA v2 (`10.6084/m9.figshare.14798004.v2`): `GPL 3.0+` (UPCT/NLM; API `null` retained, paper `CC BY 4.0`). REFUGE1: official FAQ permits publication with citation; truthful non-anonymous registration & download pending (`400` train vs `800` test). G1020: `UNAVAILABLE` — REFUGE1-only fallback applied (§4).** |
| **D2** | REFUGE1 only (REFUGE2 excluded) | **`APPROVED — CONDITIONAL`** | **Conditional on D1.** REFUGE2 excluded. Disclose image-level val split if REFUGE1 lacks patient IDs. |
| **D3** | 60 GPU-h compute threshold & Kaggle quota | **`APPROVED — CONDITIONAL`** | **Official Kaggle docs state typical 30 h/wk; API returns 6 h (`21600s`) — unresolved account-level discrepancy.** Do not alter 60 GPU-h threshold or reduce 135 runs without WP0 benchmark evidence. |
| **D4** | No PAPILA-informed tuning/retries at G1/G3 | **`APPROVED`** | Enforced at G1 and G3 (explicit resolution of §2 Rule 4 vs §9 wording). |
| **D5** | Point vCDR = TTA mean of valid samples | **`APPROVED`** | Report B0 anatomy availability and evaluation coverage in WP7. |
| **D6** | EfficientNet-B0 classifier benchmark | **`APPROVED`** | FP32 primary; AMP optional comparison. Projection: `135 × (5 × t_head + 40 × t_full)`. Executed in WP0 after D1. |
| **D7** | WP0 minimal scope | **`APPROVED`** | `scripts/audit.py`, `tests/unit/test_audit.py`, `reports/WP0.md` only. Full repo/CI deferred to WP1. |
| **D8** | SHA-256 in WP0; `pHash` deferred to WP2 | **`APPROVED`** | Follows Master Plan §9 sequencing (deviation note vs Playbook WP0 Task 4). |
| **D9** | API `422` vs `rejected_quality` distinction | **`APPROVED — PARTIAL`** | **Offline evaluation metric treatment PENDING — must be resolved before WP1.** |
| **D10** | Classifier training defaults | **`APPROVED — PARTIAL`** | **AMP requires separate explicit human approval.** |
| **D11** | Segmentation defaults + annotation logging | **`APPROVED — PARTIAL`** | **Final missing/empty/corrupt annotation edge-case rules must be recorded before WP3.** |
| **D12** | TTA/vCDR edge cases | **`APPROVED`** | `ddof=0`, linear quantiles, inclusive vertical extent, black border fill, bilinear prob-map inverse warp, threshold `0.5`. Deferred to WP6. |
| **D13** | Calibration, ECE, C1 shuffle, R2 order | **`APPROVED`** | Bounded scalar NLL $T$, equal-width 10-bin ECE, patient-level paired-eye C1 shuffle, raw-image R2 before quality gate. Deferred to WP7/WP8. |
| **D14** | `evaluate_outer.py` & localisation-failure response | **`APPROVED — PARTIAL`** | `evaluate_outer.py` → WP4; `prediction: null` + top-level referral field. **Final API schema must be approved before WP1 contract testing.** |
| **D15** | Schedule slippage & report status labels | **`APPROVED`** | Record schedule slip explicitly; use `PASS / FAIL / BLOCKED / NOT RUN`. Re-baseline dates after D3. |

---

## Authoritative Record
Full rationale, evidence citations, Master Plan references, deviations, conditions, and deferred items are recorded in **`docs/DECISIONS.md`**.

## Key Preserved Findings (No Mirrors Used)
- **PAPILA (`10.6084/m9.figshare.14798004.v2`):** Paper & 2024 Author Correction (`PMC9184612`, `PMC11024128`) are `CC BY 4.0`; official UPCT research portal & NLM Dataset Catalog list **`GPL 3.0+`** (distinct from paper licence); Figshare REST API v2 returns `license: null` for v1 & v2 (**discrepancy retained**). Final Figshare page / archive `LICENSE` confirmation & download pending.
- **REFUGE1:** Official `QandA/` FAQ (`https://refuge.grand-challenge.org/QandA/`, Q4/A3) **explicitly permits research publication with citation**; truthful, non-anonymous registration required (no abbreviations). Distinguishes **`400` annotated training images** from **`800` test images** (`400` offline + `400` online). **User registration & download pending.**
- **REFUGE2:** **Excluded** per D2. Never infer dataset permission from `arXiv:2202.08994`.
- **G1020:** **`UNAVAILABLE`** (no verified explicit dataset licence; official host `404`/`403`; **no third-party mirrors**). **Master Plan §4 REFUGE1-only fallback applied.**
- **Wundram et al. (MIDL 2024):** Establishes prior probabilistic-uncertainty pipeline (`PMLR 250:1725–1740`; repo has no `LICENSE` file). **No novelty claimed.**
- **Kaggle GPU quota:** Official docs (`https://www.kaggle.com/docs/efficient-gpu-usage`) state typical **30 h/week**; latest API (`2026-12-21T12:57:42Z`) reports **`21600s` (6.000 h)**, `timeUsed: 1355.104.0s`, remaining **`20244.90s` (5.624 h)** (`+197.27s` since `2026-12-20`) — **unresolved account-level discrepancy**. 60 GPU-h threshold unchanged.

## Hygiene Reminders
- Rotate the Kaggle API token pasted earlier in chat if desired (never saved in `D:\GlaucoTrust`).
- Check Kaggle **Active Events** to stop any idle interactive GPU session.
- Do not copy code from `annawundram/glaucoma-diagnosis-pipeline` (no licence file).
