# GlaucoTrust — Pre-WP0 Readiness Closeout Report

- **Date:** `2026-12-21`
- **Workspace:** `D:\GlaucoTrust` (`branch: main`, HEAD `fb128ce` + uncommitted closeout edits listed below)
- **Scope:** Parallel readiness investigation (A1–A4), documentation reconciliation & preparation (Phase B), pre-WP0 quality review (Phase C), and consolidated closeout reporting (Phase D). **No datasets downloaded, no accounts registered, no terms accepted, no running Kaggle sessions stopped/modified, no Master Plan/Playbook edits, no WP0/WP1 code written, no benchmarks/training run, no commits made yet.**

---

## 1. Phase A Investigation Results (A1–A4)

### A1. Dataset Permissions & Version Audit
Full details in `reports/DATASET_PERMISSION_AUDIT.md`.

| Dataset | Official Source / Version | Licence Status | Key Verified Findings (`2026-12-21`) |
|---|---|---|---|
| **PAPILA** | Figshare `https://figshare.com/articles/dataset/PAPILA/14798004` (**v2 DOI: `10.6084/m9.figshare.14798004.v2`**) | **`GPL 3.0+`** (UPCT portal & NLM Dataset Catalog); **paper is `CC BY 4.0`**; **Figshare API returns `null`** (discrepancy retained) | **v1 vs v2 API metadata diff confirmed:** v1 `590,846,547 B` (MD5 `edc0e3ae867bf5f55053b27cbfcdd774`, file ID `28454352`, pub `2022-04-29`) vs v2 **`590,857,635 B` (`+11,088 B`, MD5 `7d73fc5157d44b221a62ed5a4baf3779`, file ID `35013982`, pub `2022-05-06`, mod `2022-05-31`)**. v2 description adds `10.1038/s41597-022-01388-1` and citation notice. Archive `LICENSE`/`README` & visual Figshare check still pending human download. |
| **REFUGE1 (MICCAI 2018)** | `https://refuge.grand-challenge.org/`, `QandA/`, `Rules/` | **FAQ explicitly permits research publication with citation**; truthful non-anonymous registration required | Verified verbatim on `https://refuge.grand-challenge.org/QandA/` (Q4/A3 & Q1/A1). `arXiv:1910.03667` Table 2 distinguishes **`400` annotated training images** (`Zeiss Visucam 500`, `2124×2056`) from **`800` test images** (`400` offline + `400` online, `Canon CR-2`, `1634×1634`). Paper states offline test labels are public and online test labels are private. **Patient IDs:** not documented in `arXiv:1910.03667` (zero matches for *"both eyes"*, no subject-ID table). **User registration & download pending** (`/Download/` & `/REFUGE2018/` HTTP `403`). |
| **REFUGE2 (MICCAI 2020)** | `https://refuge.grand-challenge.org/` | **EXCLUDED (`D2`)** | Never infer dataset permission from `arXiv:2202.08994`; also adds `TOPCON TRC-NW400` (same camera model as PAPILA). |
| **G1020** | Paper cites `https://www.dfki.uni-kl.de/g1020` (`404`) | **`UNAVAILABLE`** (no verified explicit licence; `dfki.de/SDS-Info/G1020/` `403`) | Zero licence declarations in `arXiv:2006.09158`. **Third-party mirrors prohibited.** **Master Plan §4 REFUGE1-only fallback applied.** |

### A2. Kaggle Compute & Environment Audit
- **Live quota API check (`2026-12-21T12:57:42Z`):**
  - `totalTimeAllowed`: `"21600s"` (**`6.000 h`**), `minimumTimeAllowed`: `"21600s"`, `timeReserved`: `"0s"`, `isPayToScaleEnabled`: `false`, `quotaRefreshTime`: `"2026-12-26T00:00:00.000Z"`.
  - `timeUsed`: `"1355.104.0s"` (**`0.376 h`**) — up **`+197.27s`** from `2026-12-20` snapshot (`1157.84s` in `env/kaggle/evidence/kaggle_quota_v2_after.json`).
  - **Remaining:** **`20,244.90s` (`5.624 h`)**.
- **Official Kaggle documentation (`https://www.kaggle.com/docs/efficient-gpu-usage`):** States typical free weekly GPU quota is **30 hours/week** (resets weekly; varies with demand/resources).
- **Discrepancy explanation:** Root cause **cannot be determined via API alone** (`isPayToScaleEnabled: false`; possible account tier/verification state or dynamic weekly cap vs UI display pool). Recorded as an **unresolved account-level discrepancy**. **Master Plan §6 60 GPU-hour experiment threshold is NOT altered.**
- **Active sessions (read-only; none stopped):**
  - `bharadwajakshith/glaucotrust-env-setup-py312`: `COMPLETE` (lastRunTime `2026-12-20T02:22:14.163Z`).
  - `bharadwajakshith/notebookd782165caf`: HTTP `404` on `GetKernelSessionStatus` (API cannot expose interactive UI sessions; **check Kaggle UI → Active Events manually**).
- **Python 3.12 scripts & lock validation (`2026-12-21`):**
  - `py -m py_compile env/kaggle/verify_py312_env.py`: exit `0`.
  - LF line endings confirmed (`CR_count=0`) on `setup_py312_env.sh`, `run_py312.sh`, `verify_py312_env.py`.
  - `requirements-kaggle-py312.lock`: **`103` packages**, `opencv-python-headless==5.1.0.95` only, `torch==2.11.0+cu130`, `torchvision==0.26.0+cu130`.

### A3. Research & Decision-Register Audit
- **Wundram et al. (MIDL 2024) PDF cross-check:** **`17 / 17`** numeric/factual citations verified verbatim against extracted 16-page `wundram24a.pdf` (`PMLR 250:1725–1740`, `0.857`, `0.8881`, `0.899`, `0.890`, `0.653`, `0.900`, `0.884`, `0.957`, `0.930`, `1345`, `750`, `320 × 320`, `0.2`, `72`, `720`, `100`). Repository `annawundram/glaucoma-diagnosis-pipeline` has no `LICENSE` file (methodological reference only).
- **Master Plan anchors check:** **`13 / 13`** key values preserved (`488/244`, `333/87/68`, `60 GPU hours`, `135`/`90`, `K=16`, `0.80`, `95%`, `0.90`, `0.75`, `0.10`, `20 permutations`, `2000` bootstrap).
- **D1–D15 register check:** **`15 / 15`** entries formatted and consistent; **zero silent contradictions** with Master Plan. Explicit documented resolutions/deviations: `D4` (§2 Rule 4 over §9 G1/G3 retry wording), `D5` (§5.3 TTA mean over §1 *"single vCDR"*), `D8` (Master Plan §9 over Playbook WP0 Task 4), `D14` (separate top-level referral field when `prediction: null`), `D15` (schedule slip deviation + `PASS / FAIL / BLOCKED / NOT RUN`).
- **Scientific risk note:** Wundram et al. Table 1 showed probabilistic gains on **RTC**, **not CDR alone** (`0.888` det. U-Net vs `0.869–0.890` probabilistic). Neutral/negative `M2 - M1` outcome in GlaucoTrust is scientifically plausible and permitted by G4. **No novelty claimed.**

### A4. Workspace & Integrity Audit (`2026-12-21`)
- **Repo root / branch:** `D:/GlaucoTrust`, branch `main` (HEAD `fb128ce`).
- **Authority files vs `073c93a`:**
  - `docs/GlaucoTrust Master Plan.md`: `True` (`17,155 B`, SHA-256 `C6E647394300E218F50857708625857E66F8916061DF829752E66D82B358819E`).
  - `GlaucoTrust_Antigravity_Execution_Playbook.md`: `True` (`28,973 B`, SHA-256 `E8B6B0865889CD423958BF8BACA905CD97C81F8FFABB6BA9BD1EF9CA6DA0CE43`).
- **Raw evidence integrity:** `12 / 12` files under `env/kaggle/evidence/` match `HEAD` blobs byte-for-byte (`EVIDENCE_MISMATCHES=0`).
- **Tracked files hygiene:** `29` tracked files; `BAD_TRACKED=[]` (zero datasets, patient images, checkpoints, DBs, or archives); `SECRET_HITS=[]` across entire working tree.
- **`.gitignore` spot-checks:** `8 / 8` ignored (`data/raw/papila/PAPILA.zip`, `RET001OD.jpg`, `refuge1/train.png`, `models/x.safetensors`, `checkpoints/x.pt`, `audit.db`, `.env`, `kaggle.json`).
- **Disk capacity:** `D:\` has **`188.69 GB` free** (`6.62 GB` used); `D:\GlaucoTrust\data\raw\` is empty (`0` items).

---

## 2. Phase B — Preparation Completed (Non-Blocking)

### Official Acquisition Sources (Human Executes Only)
- **PAPILA v2:** `https://figshare.com/articles/dataset/PAPILA/14798004` (`10.6084/m9.figshare.14798004.v2`, `PAPILA.zip`, `590,857,635 B`, MD5 `7d73fc5157d44b221a62ed5a4baf3779`).
- **REFUGE1:** `https://refuge.grand-challenge.org/` (register truthfully, non-anonymously, no abbreviations → accept terms personally → download REFUGE1 archives only; **do NOT download REFUGE2**).
- **G1020:** **Do NOT download** (`UNAVAILABLE`, REFUGE1-only fallback applied).

### Expected Local Raw Dataset Folder Structure (`gitignored`)
```text
D:\GlaucoTrust\data\raw\
  papila\
    PAPILA.zip                 # verify MD5 7d73fc5157d44b221a62ed5a4baf3779 (v2)
    (extracted folders as shipped: FundusImages/, ClinicalData/, ExpertsSegmentations/, HelpCode/)
  refuge1\
    (downloaded official archives + extracted train/ & test/ subsets as shipped)
```
*(Do not rename source files, alter labels, or place raw files outside `data/raw/`.)*

### Kaggle Environment Startup & Verification Commands (Future Sessions)
```bash
# On a fresh Kaggle GPU T4 x2 session (Internet ON):
bash env/kaggle/setup_py312_env.sh 2>&1 | tee /kaggle/working/setup_py312_env.log
bash env/kaggle/run_py312.sh env/kaggle/verify_py312_env.py 2>&1 | tee /kaggle/working/verify_py312_env.log
```
*Always run GlaucoTrust scripts via `env/kaggle/run_py312.sh` (refuses Python 3.13) or select kernel `Python 3.12 (GlaucoTrust uv)` interactively.*

### Approved WP0 Benchmark Execution Protocol (`D6`, NOT YET RUN)
- **Model:** `timm` `efficientnet_b0` classifier only (`384×384`, batch `16`, `~390` train images = 4/5 of 488, 1 Kaggle Tesla T4 via `env/kaggle/run_py312.sh`).
- **Precision:** **FP32 primary** (governs the 60 GPU-h rule). **AMP (FP16)** logged separately as an optional comparison only.
- **Measurements:** `t_head` (1 head-only epoch), `t_full` (1 full-layer epoch), data-loading & augmentation included, peak VRAM, CUDA/torch/PyTorch/commit metadata, raw logs.
- **Conservative projection formula:** `projected_gpu_hours = 135 × (5 × t_head + 40 × t_full) / 3600` (no early-stopping discount).
- **Compute rule (§6, `D3`):** Keep 135 runs (seeds 11, 22, 33) if `<= 60` GPU h; reduce to 90 runs (seeds 11, 22) only if measured projection `> 60` GPU h.

### WP0 Execution Checklist (`D7` Minimal Scope — Ready Once Unlocked)
1. Confirm `D1` human confirmations & raw archives present in `D:\GlaucoTrust\data\raw\`.
2. Implement `scripts/audit.py` (reconcile 244 patients / 488 eyes / `333-87-68`, raw codes `0/1/2` vs files & 2024 correction, record archive version/MD5 & per-file **SHA-256** only per `D8`, inspect REFUGE1 `400` train / `800` test masks & patient-ID presence, check no PAPILA path leaks).
3. Implement `tests/unit/test_audit.py` (synthetic fixtures only; never written to `reports/`).
4. Run `pytest` and `ruff` via Python 3.12 env; run `python scripts/audit.py` (via `run_py312.sh` on Kaggle or local Python 3.12).
5. Run approved `D6` one-epoch EfficientNet-B0 FP32 benchmark (+ optional AMP comparison) on Kaggle Tesla T4; apply `D3` 60 GPU-h rule.
6. Write `reports/WP0.md` using Master Plan §11 headings + `PASS / FAIL / BLOCKED / NOT RUN` (`D15`), noting schedule slip and raw outputs; commit scripts & report; **stop at G0**.

---

## 3. Phase C — Pre-WP0 Readiness Scorecard

*(Labels per `D15`. Every `PASS` cites real evidence.)*

| # | WP0 Prerequisite (Master Plan) | Status | Evidence / Reason |
|---|---|---|---|
| 1 | Workspace outside OneDrive, Git initialized, `.gitignore` & raw-evidence `.gitattributes` | **`PASS`** | `D:/GlaucoTrust`, `main`, `EVIDENCE_MISMATCHES=0`, `BAD_TRACKED=[]`, `SECRET_HITS=[]`, `188.69 GB` free |
| 2 | Master Plan & Execution Playbook unmodified | **`PASS`** | Byte-for-byte match vs `073c93a` (SHA-256 verified in A4) |
| 3 | Python 3.12.15 Kaggle GPU env, headless OpenCV, lock & interpreter guard | **`PASS`** | `env/kaggle/ENVIRONMENT_REPORT.md` v2, `env/kaggle/evidence/env_verification_py312.json`, `requirements-kaggle-py312.lock` (103 pkgs, `CR_count=0`, `py_compile` exit `0`) |
| 4 | Prior-art comparison (Wundram et al., MIDL 2024 full paper + code) | **`PASS`** | `reports/PRIOR_ART_REVIEW.md` (`17/17` PDF numbers verified in A3) |
| 5 | D1–D15 decisions formally recorded (`docs/DECISIONS.md`) | **`PASS`** | `eb533d0`, `15/15` entries verified against Master Plan anchors (`13/13`) |
| 6 | Compute benchmark protocol & SHA-256 audit scope approved | **`PASS`** | `docs/DECISIONS.md` (`D6`, `D7`, `D8`, `D15`) |
| 7 | PAPILA v2 licence & archive confirmation (`10.6084/m9.figshare.14798004.v2`) | **`BLOCKED`** | `GPL 3.0+` recorded (UPCT/NLM; API `null` retained); human visual Figshare check, archive `LICENSE` inspection & manual download pending |
| 8 | REFUGE1 permission, registration, masks (`400`/`800`) & download | **`BLOCKED`** | FAQ permits publication with citation; truthful non-anonymous registration, download-page check & manual download pending (`G1020` unavailable → REFUGE1-only fallback) |
| 9 | Dataset counts & identifiers reconciled (`244` / `488` / `333-87-68`, `0/1/2`) | **`NOT RUN`** | `data/raw/` empty (`0` items); requires item 7 & 8 |
| 10 | SHA-256 checksum audit (`scripts/audit.py`) | **`NOT RUN`** | Requires WP0 authorization & items 7–8 |
| 11 | GPU quota UI reconciliation (`30 h` docs vs `6 h` API) | **`BLOCKED`** | Latest API `21600s` (`5.624 h` left, `+197.27s` since 20 Dec); human must check UI **Settings → Quotas** & **Active Events** |
| 12 | One-epoch EfficientNet-B0 FP32 benchmark (`D6`) & 60 GPU-h rule | **`NOT RUN`** | Requires datasets & WP0 authorization |
| 13 | WP0 tests & `ruff` (`tests/unit/test_audit.py`) | **`NOT RUN`** | WP0 implementation not started |
| 14 | `reports/WP0.md` (§11 format) & G0 approval package | **`NOT RUN`** | Final output of authorized WP0 |
| 15 | Separate written human authorization to start WP0 | **`BLOCKED`** | Not yet granted |

**Overall WP0 verdict:** **`BLOCKED` (ready to launch immediately after the single Human Action Packet is completed).**

---

## 4. Unresolved Technical Ambiguities & Remaining Risks

- **Open pre-WP1 / pre-WP3 / pre-WP4 sub-items (do NOT block WP0):**
  - `D9`: Offline evaluation metric treatment for rejected (`< 512 px` / brightness) images — **before WP1**.
  - `D14`: Final complete API response schema (exact top-level referral field name, manifest enums, PNG format, `policy.yaml`) — **before WP1 contract tests**.
  - `D11`: Final missing/empty/corrupt external annotation edge-case rules — **before WP3**.
  - `D10`: Explicit AMP approval (optional; FP32 default) — **before WP4**.
- **Key remaining risks:**
  1. **Single-dataset external segmentation (`REFUGE1` only):** Dropping `G1020` reduces external training diversity (especially if only `400` training masks are publicly usable vs `800`), increasing risk of failing G1/G3 under cross-camera shift to PAPILA (`Topcon TRC-NW400`).
  2. **6 h/week Kaggle GPU quota (if API reflects true cap):** Would make a 30–60 GPU-h WP4 run span 5–10 weeks unless an alternate ≥8 GB GPU is available.
  3. **Quota drain (`+197.27s` overnight):** Suggests an idle interactive session or brief usage; verify Kaggle **Active Events**.
  4. **PAPILA v1 vs v2 (`+11,088 B`):** Exact internal file difference must be verified after downloading v2.
  5. **Wundram et al. empirical caution:** CDR alone did not beat deterministic U-Net in Table 1; neutral/negative `M2 - M1` result remains plausible.
  6. **Schedule slip:** Today is `2026-12-21` (past Master Plan WP0 `7–13 Dec` and WP1/WP2 `14–20 Dec`).
  7. **Token rotation:** Rotate the Kaggle API token previously pasted in chat if desired (never saved in `D:\GlaucoTrust`).

---

## 5. Pending Git Diff Note

Four files were modified during reconciliation (`docs/DECISIONS.md`, `reports/DATASET_PERMISSION_AUDIT.md`, `reports/HUMAN_DECISION_BRIEF.md`, `reports/WP0_READINESS_REPORT.md`) plus two new reports created (`reports/READINESS_CLOSEOUT.md`, `reports/HUMAN_ACTION_PACKET.md`). **Nothing has been committed yet** pending human review of the proposed diff.
