# GlaucoTrust — Consolidated Human Action Packet (Unlock WP0)

- **Date:** `2026-12-21`
- **Workspace:** `D:\GlaucoTrust`
- **Purpose:** One single checklist collecting **every** human action required to unblock and start **WP0** (no piecemeal follow-up prompts).

---

## Single Sequence to Unlock WP0 (Steps 1–6)

### Step 1 — Confirm & Download PAPILA v2 (`10.6084/m9.figshare.14798004.v2`)
1. Open `https://figshare.com/articles/dataset/PAPILA/14798004` in your browser.
2. Visually confirm the displayed licence text (noting UPCT portal & NLM Dataset Catalog list **`GPL 3.0+`**, while Figshare API returns `null` and the *Scientific Data* paper is `CC BY 4.0`). Save a screenshot or copy the exact licence text.
3. Download **`PAPILA.zip` (v2)** — expected size **`590,857,635` bytes**, MD5 **`7d73fc5157d44b221a62ed5a4baf3779`** — either in your browser OR via the prepared human-run script (after reviewing terms):
   ```powershell
   py D:\GlaucoTrust\tools\download_papila_v2.py --i-verified-official-licence
   ```
   Destination:
   ```text
   D:\GlaucoTrust\data\raw\papila\PAPILA.zip
   ```
4. Extract inside `D:\GlaucoTrust\data\raw\papila\` (do **not** rename files or alter labels) and check whether any `LICENSE` or `README` file inside specifies terms differing from `GPL 3.0+`.
   - *If academic research use is NOT permitted → STOP the project and re-scope (Master Plan §4).*

### Step 2 — Register Truthfully & Download REFUGE1 (NOT REFUGE2)
1. Register/sign in at `https://grand-challenge.org/` using your **true full name, full affiliation (department, university/institute, country — no abbreviations), and email** (required by `https://refuge.grand-challenge.org/Rules/` and `QandA/`).
2. Accept REFUGE1 participation/download terms **personally** and save a screenshot/quote of the authenticated download-page terms.
3. Download **REFUGE1** archives ONLY (do **NOT** download REFUGE2) into:
   ```text
   D:\GlaucoTrust\data\raw\refuge1\
   ```
4. Extract inside `D:\GlaucoTrust\data\raw\refuge1\` and run the read-only validator (covers both PAPILA v2 and REFUGE1 without altering any archive):
   ```powershell
   py D:\GlaucoTrust\tools\verify_raw_datasets.py --output D:\GlaucoTrust\data\raw\_validation_report.json
   ```
   Check the JSON output for:
   - Which REFUGE1 subsets (`400` training / `400` offline test / `400` online test) contain BMP masks (`0` cup, `128` disc ring, `255` background)?
   - Whether any metadata file (CSV/XLSX/JSON) includes patient/subject IDs.
   - Any missing/unreadable images, unsafe zip members, or CRC errors.
   - *(Note: G1020 is recorded `UNAVAILABLE` — Master Plan §4 REFUGE1-only fallback applied; do NOT download G1020 from Kaggle/Hugging Face mirrors.)*

### Step 3 — Verify Kaggle GPU Quota & Active Sessions (`D3`)
1. Open Kaggle UI → **Account / Settings → Quotas** and record the exact weekly GPU quota shown (resolving **30 h official docs vs 6 h / `21600s` API** discrepancy; latest API check showed **`5.624 h` remaining**, `+197.27s` used since `2026-12-20`).
2. Open Kaggle UI → **Active Events** (left/bottom pane) and stop any idle interactive GPU session (such as `notebookd782165caf`) if you are not actively using it.
3. Note whether you have an alternate ≥8 GB GPU available if the true cap is 6 h/week and the WP0 benchmark projects substantial runtime.

### Step 4 — Security Hygiene (Recommended)
- Rotate/revoke the Kaggle API token that was pasted in chat during initial setup (confirmed never saved inside `D:\GlaucoTrust`). When needed for future batch runs, pass it via environment variable (`KAGGLE_API_TOKEN`) rather than chat.

### Step 5 — Approve Committing the Readiness Closeout Diff
- Review the exact proposed diff reported in chat for:
  - `docs/DECISIONS.md`
  - `reports/DATASET_PERMISSION_AUDIT.md`
  - `reports/HUMAN_DECISION_BRIEF.md`
  - `reports/WP0_READINESS_REPORT.md`
  - `reports/READINESS_CLOSEOUT.md`
  - `reports/HUMAN_ACTION_PACKET.md`
- Reply approving commit (or listing edits).

### Step 6 — Send Separate Written WP0 Authorization
Once Steps 1–5 are complete, paste/confirm with your recorded facts:

```text
WP0 AUTHORIZATION:
- PAPILA v2 licence confirmed: [exact quote / GPL 3.0+ confirmed / archive LICENSE notes]
- PAPILA.zip placed in D:\GlaucoTrust\data\raw\papila\ (MD5 verified: yes/no)
- REFUGE1 registration & download terms confirmed: [exact quote]
- REFUGE1 placed in D:\GlaucoTrust\data\raw\refuge1\ (masks present for: [400 train / +400 offline test]; patient IDs: [yes/no])
- G1020 excluded under REFUGE1-only fallback: CONFIRMED
- REFUGE2 excluded: CONFIRMED
- Kaggle UI weekly GPU quota observed: [X hours] (Active Events idle sessions stopped: yes/no)
- Approved to commit closeout docs: yes/no

I authorize Antigravity to execute WP0 only (scripts/audit.py, tests/unit/test_audit.py, D6 FP32 EfficientNet-B0 benchmark + optional AMP comparison, SHA-256 audit, and reports/WP0.md) and stop at G0.
```

---

## Later Items (NOT Blocking WP0 — Handle Before Indicated WP)
- **Before WP1:** Approve offline rejection metric treatment (**D9**) and final complete API response/manifest/`policy.yaml` schema (**D14**).
- **Before WP3:** Approve final missing/empty/corrupt external annotation edge-case rules (**D11**).
- **Before WP4:** Decide whether to approve **AMP (FP16)** (**D10**; FP32 is default).
- **Before WP9:** Confirm updated calendar milestones after **D3** (**D15**).
