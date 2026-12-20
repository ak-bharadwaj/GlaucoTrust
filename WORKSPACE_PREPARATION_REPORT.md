# GlaucoTrust — Workspace Preparation Report

**Scope:** Workspace preparation ONLY. No migration performed, no files deleted/moved/overwritten, Git not initialized, Master Plan & Execution Playbook unmodified, no datasets downloaded, no WP0/WP1 started, no model training.

---

## 1. Current Project Location & Target Inspection

- **Current location:** `C:\Users\dorni\OneDrive\Desktop\nazi-project`
  - **Risk:** OneDrive-synced folder — unsuitable for datasets, patient images, SQLite audit DBs, `.venv`, checkpoints, or Git working tree (risk of accidental cloud upload, file locks, slow I/O, and sync conflicts).
  - **Git state:** Not a Git repository (`git version 2.54.0.windows.1`; global `user.name` and `user.email` are already configured; `core.autocrlf` and `init.defaultBranch` are unset).
- **Proposed target location:** `D:\GlaucoTrust`
  - **Status:** Does **not** exist yet (`TARGET_DOES_NOT_EXIST: D:\GlaucoTrust`).
  - **Drive `D:\` capacity:** **188.69 GB free** (`6.62 GB used`) — ample space for repo, future datasets (outside Git), local venv, and artifacts.
- **Secret scan (pre-migration):** `NO_SECRETS_FOUND` across all 19 pre-existing files (verified no `KGAT_`, `KAGGLE_API_TOKEN`, or `KAGGLE_KEY` strings exist anywhere in the workspace).

---

## 2. Full Inventory of Existing Files (Pre-Migration Baseline)

19 pre-existing files (`140,053 bytes`), recorded with exact SHA-256 checksums for post-copy verification:

| Relative Path | Bytes | SHA-256 |
|---|---:|---|
| `docs/GlaucoTrust Master Plan.md` | 17,155 | `C6E647394300E218F50857708625857E66F8916061DF829752E66D82B358819E` |
| `GlaucoTrust_Antigravity_Execution_Playbook.md` | 28,973 | `E8B6B0865889CD423958BF8BACA905CD97C81F8FFABB6BA9BD1EF9CA6DA0CE43` |
| `env/kaggle/ENVIRONMENT_REPORT.md` | 12,644 | `ED630B15F94021898AD1149B0BE1995C01DB9341221CAA5B7679318923B6418F` |
| `env/kaggle/glaucotrust_kaggle_env_setup.ipynb` | 32,655 | `8524EEEBF7F57B28CFEE100DBB5943DA82ED06EC7DAA00EF21F003E1FA6ECB88` |
| `env/kaggle/run_py312.sh` | 1,022 | `081A65E783D2A42E709540FAA89A948EF45D900F20B001448C209877C3605C8F` |
| `env/kaggle/setup_py312_env.sh` | 5,717 | `9B7325C5E4FC371D8D267E66D13EAC2FB04A2885D38B28B8BAB261F29319B6DE` |
| `env/kaggle/verify_py312_env.py` | 15,838 | `5924327CDDFF13EC74221E48E9C5BB7EE9003F56612D25B0F39DC02618FDB92A` |
| `env/kaggle/evidence/base_kernel_info.json` | 297 | `A8A239FDBE66799296207280F1BA70BE056EEDAAC763EBE29F158A4E06E84E88` |
| `env/kaggle/evidence/env_verification_py312.json` | 7,769 | `C092E613324B98EB6BF6D3560B43A6D96C73BC4584E3549B225E73E177042D3C` |
| `env/kaggle/evidence/kaggle_quota_after.json` | 378 | `522E53F3187AB96567CA19DF0983F09CF414D6CD0FF1BB294645792A323DB51C` |
| `env/kaggle/evidence/kaggle_quota_v2_after.json` | 379 | `BC2E36831358145D8363F6517C2FE2B5732E10B536E3BFED45E4A4EB1C333159` |
| `env/kaggle/evidence/kernel_probe_py312.json` | 935 | `42B070CC79E0DBA218AC11759CA87749846CD1424208C6ECA5C75546C386202A` |
| `env/kaggle/evidence/opencv_dependency_audit.txt` | 586 | `F805B3AFCF85DD5AF9F6AE8100EBE2B4AEDBB068B54938424C82B96465379F13` |
| `env/kaggle/evidence/requirements-kaggle-py312.lock` | 1,948 | `39F550620FBFB2F2E2E33943FAADCCA48E3FA2CB673CC04A1CE295524ACC3F9F` |
| `env/kaggle/evidence/setup_py312_env.log` | 10,383 | `FCC947F5857B335512FC92D85F497D183D34EC79E3DECD670006C827B38EC449` |
| `env/kaggle/evidence/torch_constraints.txt` | 46 | `7120835868026168FD513E3E6B776C2DB71A626CFC2776135F103687FB26F154` |
| `env/kaggle/evidence/uv_pip_check.txt` | 126 | `AF0E9C384B2FE3960B90E8FDEF96821D2BF69F482F87F74A4799175DD1D3C307` |
| `env/kaggle/evidence/uv_pip_check_exit_code.txt` | 2 | `9A271F2A916B0B6EE6CECB2426F0B3206EF074578BE55D9BC94F6F3FE3AB86AA` |
| `env/kaggle/evidence/verify_py312_env.log` | 3,200 | `CC4923EF773219DEB6CD9450080AF8596EBA79453B0DE28F50858637509B977` |

**Files added by this preparation task (non-destructive drafts):**
- [.gitignore](file:///c:/Users/dorni/OneDrive/Desktop/nazi-project/.gitignore) (draft awaiting human review before `git init`)
- [WORKSPACE_PREPARATION_REPORT.md](file:///c:/Users/dorni/OneDrive/Desktop/nazi-project/WORKSPACE_PREPARATION_REPORT.md) (this report)

*(No pre-existing file was modified, moved, or deleted.)*

---

## 3. Migration Checklist (`OneDrive` → `D:\GlaucoTrust`)

**Principle: Copy-first, verify byte-for-byte, keep OneDrive source intact until human signs off on deletion.**

1. **Human approval:** Confirm approval to create `D:\GlaucoTrust` and copy files (and confirm whether to leave `GlaucoTrust_Antigravity_Execution_Playbook.md` at repo root or keep as-is — default: preserve exact relative paths during migration).
2. **Pre-copy check:** Confirm no editor/process holds files open in `C:\Users\dorni\OneDrive\Desktop\nazi-project`. Confirm OneDrive has finished syncing the 21 files.
3. **Create target directory & copy (non-destructive):**
   ```powershell
   New-Item -ItemType Directory -Path "D:\GlaucoTrust" -Force
   robocopy "C:\Users\dorni\OneDrive\Desktop\nazi-project" "D:\GlaucoTrust" /E /COPY:DAT /R:2 /W:2 /NP
   ```
   *(Note: `robocopy` exit codes `0–7` mean success; `>= 8` means failure.)*
4. **Verify file count and SHA-256 checksums** against Section 2 table:
   ```powershell
   Get-ChildItem -Force -Recurse -File "D:\GlaucoTrust" | Sort-Object FullName | ForEach-Object {
       $h = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash
       $rel = $_.FullName.Substring("D:\GlaucoTrust\".Length).Replace('\', '/')
       "$rel|$($_.Length)|$h"
   }
   ```
   Confirm **every single file** matches size and SHA-256 identically (including the 19 baseline files plus `.gitignore` and `WORKSPACE_PREPARATION_REPORT.md`).
5. **Re-open workspace in Antigravity/IDE at `D:\GlaucoTrust`.**
6. **Optional post-migration link hygiene (only if approved):** Note that `env/kaggle/ENVIRONMENT_REPORT.md` currently contains `file:///c:/Users/dorni/OneDrive/Desktop/nazi-project/...` links; after migration they can be updated to relative paths or `D:/GlaucoTrust/...` (do **not** touch `docs/GlaucoTrust Master Plan.md` or `GlaucoTrust_Antigravity_Execution_Playbook.md`).
7. **Keep old OneDrive folder untouched** as a read-only backup until `D:\GlaucoTrust` has its verified initial Git commit and the human explicitly authorizes removing `C:\Users\dorni\OneDrive\Desktop\nazi-project`.
8. **Optional external data directory layout (recommended):** Place future raw datasets under `D:\GlaucoTrust\data\raw\` (gitignored) **or** even better, `D:\GlaucoTrust_data\raw\` outside the Git working tree entirely (zero risk of accidental `git add`).

---

## 4. `.gitignore` Review Summary

Draft saved at [.gitignore](file:///c:/Users/dorni/OneDrive/Desktop/nazi-project/.gitignore). Covers:

- **Datasets:** `/data/raw/`, `/data/interim/`, `/data/processed/`, `/data/external/`, `/data/downloads/`, `/data/cache/`, `/datasets/`, `/papila/`, `/refuge/`, `/g1020/`, archive formats (`*.zip`, `*.tar*`, `*.7z`, `*.rar`).
- **Patient images & runtime artifacts:** `/uploads/`, `/artifacts/`, `/runtime/`, `/static/generated/`, `/tmp/`, image & medical extensions (`*.png`, `*.jpg`, `*.jpeg`, `*.tif*`, `*.bmp`, `*.webp`, `*.gif`, `*.dcm`, `*.nii*`, `*.nrrd`).
- **Checkpoints & weights:** `/checkpoints/`, `/models/`, `/weights/`, `/bundles/`, `/outputs/`, `/runs/`, `/mlruns/`, `/wandb/`, and `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.onnx`, `*.bin`, `*.h5`, `*.pkl`, `*.joblib`, `*.npy`, `*.npz`.
- **Virtual environments & caches:** `.venv/`, `venv/`, `virtualenv/`, `conda-env/`, `.uv-cache/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.ruff_cache/`, `.mypy_cache/`, `htmlcov/`, `/build/`, `/dist/`, `*.egg-info/`.
- **SQLite databases:** `*.db`, `*.sqlite`, `*.sqlite3`, and `-wal`/`-shm`/`-journal` sidecars.
- **Credentials & secrets:** `.env`, `.env.*` (`!.env.example`), `.kaggle/`, `kaggle.json`, `*credentials*.json`, `*secret*`, `*token*`, `*.pem`, `*.key`, `*.pfx`, `*.p12`, `.netrc`.
- **Generated logs & temp files:** `/logs/`, `*.log` (except explicitly negated `!env/kaggle/evidence/*.log`), `*.tmp`, `*.bak`, `.ipynb_checkpoints/`.
- **OS / IDE files:** `.DS_Store`, `Thumbs.db`, `desktop.ini`, `.vscode/`, `.idea/`, `*.swp`.

**Safety notes built into `.gitignore`:**
- Uses **anchored root paths** (`/models/`, `/artifacts/`, `/uploads/`) so future source code in `src/glaucotrust/models/` is **not** accidentally ignored.
- Uses **`.env` / `.env.*`**, not `env/`, so `env/kaggle/` scripts and evidence **are** tracked.
- Keeps `data/manifests/` and `data/splits/` trackable (per Master Plan §8: `data/(raw ignored, manifests, splits)`).

---

## 5. Git Initialization Plan (Not Yet Executed)

Run inside **`D:\GlaucoTrust`** only **after** human approves migration and `.gitignore`:

1. **Initialize repo on `main`:**
   ```powershell
   Set-Location "D:\GlaucoTrust"
   git init -b main
   ```
2. **Prevent Windows CRLF corruption of Linux/Kaggle shell scripts:**
   Add a minimal `.gitattributes` (awaiting human approval):
   ```gitattributes
   * text=auto
   *.sh text eol=lf
   *.py text eol=lf
   *.yml text eol=lf
   *.yaml text eol=lf
   *.md text eol=lf
   *.lock text eol=lf
   ```
   *(Critical because global `core.autocrlf` is unset on this host; CRLF in `setup_py312_env.sh` or `run_py312.sh` breaks bash on Kaggle!)*
3. **Verify ignore rules before staging:**
   ```powershell
   git status --ignored -s
   ```
   Confirm zero ignored/secret/data files would be staged; run a quick pattern check for `KGAT_`, `KAGGLE_API_TOKEN`, `KAGGLE_KEY`.
4. **Stage and review initial commit (baseline only — no WP0/WP1 code):**
   ```powershell
   git add .gitignore docs/GlaucoTrust\ Master\ Plan.md GlaucoTrust_Antigravity_Execution_Playbook.md env/kaggle/ WORKSPACE_PREPARATION_REPORT.md
   # (also .gitattributes if approved)
   git diff --cached --stat
   ```
   Verify exact file count and that no large binary, image, dataset, DB, checkpoint, or secret is staged.
5. **Commit baseline:**
   ```powershell
   git commit -m "chore: establish GlaucoTrust baseline and Kaggle py312 env evidence"
   ```
6. **Optional remote:** Keep **local-only** initially, or push only to a **private** repository after confirming zero sensitive data (note: never attach datasets, checkpoints, or Kaggle credentials to git/CI per Rule 7).

---

## 6. Version-Controlled vs Local-Only Matrix

| Category | Version-Controlled (Git) | Local-Only (Never in Git/CI) |
|---|---|---|
| **Planning & governance** | `docs/GlaucoTrust Master Plan.md`, `GlaucoTrust_Antigravity_Execution_Playbook.md`, future `docs/DECISIONS.md` | — |
| **Environment setup & evidence** | `env/kaggle/*.sh`, `*.py`, `*.ipynb`, `ENVIRONMENT_REPORT.md`, `env/kaggle/evidence/*` (text/JSON/lock/logs, zero secrets) | Local `.venv/`, `/opt/glaucotrust-py312/`, `.uv-cache/` |
| **Workspace & repo config** | `.gitignore`, `.gitattributes` (proposed), future `pyproject.toml`, lock file, CI workflows | `.vscode/`, `.idea/`, OS metadata |
| **Data & splits** | Future `data/manifests/*.csv`, `data/splits/*` (metadata/hashes only, no images or clinical PII) | `data/raw/` (PAPILA, REFUGE, G1020), `data/interim/`, `data/processed/`, any patient image or raw contour |
| **Models & bundles** | Bundle *code*, config YAMLs, hash manifests (`manifest.json` metadata when appropriate — verify no paths/PII) | `*.safetensors`, `*.pt`, `*.pth`, `*.ckpt`, `/checkpoints/`, `/models/`, `/bundles/` |
| **Reports & evaluation** | Future `reports/WPn.md`, `reports/test_ledger.csv` (append-only!), aggregate metrics JSON/CSV (per §2 Rule 2 & 6) | Per-request uploaded images, Grad-CAM/mask artifact PNGs under `/uploads/` or `/artifacts/` |
| **Application & DB** | Future `src/glaucotrust/`, `scripts/`, `app.py`, `tests/` (with non-patient synthetic fixtures only if explicitly unignored) | SQLite audit DB (`*.db`, `*.sqlite*`, WAL/SHM), runtime logs |
| **Credentials** | `.env.example` (blank placeholders only) | `.env`, `kaggle.json`, API tokens (`KAGGLE_API_TOKEN`), keys/certs |

---

## 7. Items Requiring Human Approval Before Executing Migration / Git Init

1. Approve copying `C:\Users\dorni\OneDrive\Desktop\nazi-project` → `D:\GlaucoTrust` (and keeping the OneDrive copy as backup until verified).
2. Confirm whether `GlaucoTrust_Antigravity_Execution_Playbook.md` stays at repo root or moves to `docs/`.
3. Approve [.gitignore](file:///c:/Users/dorni/OneDrive/Desktop/nazi-project/.gitignore) (and confirm whether you also want `.gitattributes` with LF enforcement for `*.sh`/`*.py`/`*.lock`).
4. Approve running `git init -b main` and creating the initial baseline commit in `D:\GlaucoTrust`.
5. Confirm whether to update the `file:///` links inside `env/kaggle/ENVIRONMENT_REPORT.md` to relative links after moving.
6. Confirm preferred raw-dataset location for later (e.g., `D:\GlaucoTrust_data\raw\` vs `D:\GlaucoTrust\data\raw\`).
7. Reminder of open pre-WP0 items (still pending): Kaggle **6 h vs 30 h** UI quota check & powering off any idle interactive GPU session, rotating the chat-pasted Kaggle token if desired, dataset licence confirmation & acquisition, and full-text Wundram et al. (MIDL 2024) review.

**STOPPED here as instructed. Waiting for your approval before moving files, initializing Git, or starting WP0.**
