# GlaucoTrust — WP0 Report (PAPILA v2 Reconciled & Verified; REFUGE1 & D6 Benchmark Pending)

WP / commit: WP0 (PAPILA v2 reconciled & benchmark_d6.py discovery verified at 244/195/390; REFUGE1, D3 quota check & D6 GPU run pending) / prior HEAD d58cc66

> **IMPORTANT:** **WP0 is NOT complete and G0 is NOT ready.** `REFUGE1` registration/download (`D1`/`D2`), Kaggle UI quota check (`D3`), and execution of the `D6` Tesla T4 benchmark remain **`BLOCKED`** or **`NOT RUN`**.

---

## Files changed
- `scripts/benchmark_d6.py` (fixed `sys.modules[spec.name] = mod` registration before `spec.loader.exec_module(mod)` when loading `scripts/audit.py` on Python `3.12.15`; benchmark execution remains **`NOT RUN`**)
- `tests/unit/test_benchmark_d6.py` (added `test_discover_papila_samples_three_row_xlsx_no_torch` — end-to-end synthetic 3-row XLSX folder test, no `torch` needed; total `21` unit tests)
- `reports/WP0.md` (recorded `discover_papila_samples` real-data CPU dry-run output matching `244 / 195 / 390`, `pytest` `21 passed`, and `ruff` clean output)
- *(Previously committed at `d58cc66`: `docs/DECISIONS.md` `D16`, `scripts/audit.py` 3-row XLSX header fix, `tests/unit/test_audit.py` 16 tests; at `27cc1cc`: `reports/WP1_DECISION_PROPOSALS.md`.)*
- **Untouched:** `docs/GlaucoTrust Master Plan.md`, `GlaucoTrust_Antigravity_Execution_Playbook.md`, `docs/DECISIONS.md`, `tools/download_papila_v2.py`, `tools/verify_raw_datasets.py`, `env/kaggle/evidence/`, all raw files in `data/raw/papila/` (gitignored; nothing deleted or renamed). No WP1 code, no Kaggle run, no training, no datasets committed.

---

## PAPILA v2 Licence & Provenance Confirmation (`2026-12-22`)
- **Human confirmation:** **`PERMITTED`** — human confirmed academic use of PAPILA v2 under **GPL 3.0**.
- **Archive downloaded & verified (`tools/download_papila_v2.py`):**
  - Source / DOI: `https://ndownloader.figshare.com/files/35013982` (`10.6084/m9.figshare.14798004.v2`)
  - Path: `D:\GlaucoTrust\data\raw\papila\PAPILA.zip` (preserved intact alongside extracted directory)
  - Size: `590,857,635` bytes (`size_match: true`)
  - MD5: `7d73fc5157d44b221a62ed5a4baf3779` (`md5_match: true`)
  - SHA-256: `15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D`
  - ZIP safety/CRC (`tools/verify_raw_datasets.py`): `zip_readable: true`, `crc_ok: true`, `bad_crc_member: null`, `unsafe_members: []`, `file_member_count: 2969`, `uncompressed_bytes: 618217486`
- **Archive contents caveats (recorded transparently):**
  - **No `LICENSE` file** is included inside `PAPILA.zip`.
  - The internal `README.md` reads `# PAPILAv1.1` (plus the paper citation sentence), although the downloaded archive is the official **Figshare v2** release (`10.6084/m9.figshare.14798004.v2`).
  - `ExpertsSegmentations/Contours/` contains `1,963` `.txt` files: all `1,952` canonical contour files (`488 × 4`) plus `11` `" 2.txt"` copies differing **solely in `CRLF` vs `LF` line endings** (`0` point differences; normalized bytes identical across `11/11`). Per approved **`docs/DECISIONS.md` `D16`**, code uses the original files and ignores the `" 2.txt"` copies; no raw files were deleted or renamed.

---

## Python 3.12.15 Environment Verification (`2026-12-21`)
- **Local isolated CPU environment (gitignored):** `D:\GlaucoTrust\.venv\Scripts\python.exe` — **`Python 3.12.15`** (installed via `uv 0.14.0`, matching Kaggle's exact `3.12.15` patch version).
- **Packages installed (exact match to `env/kaggle/evidence/requirements-kaggle-py312.lock`):** `pillow==13.0.0`, `numpy==2.5.5`, `pytest==9.2.0`, `ruff==0.17.8`. Zero CUDA packages installed locally; zero Kaggle GPU quota consumed.
- **Verified Kaggle GPU environment (for data-dependent benchmark & training):** Isolated `Python 3.12.15`, `torch 2.11.0+cu130`, `torchvision 0.26.0+cu130`, `2 × Tesla T4` (`14.56 GiB` each), `opencv-python-headless 5.1.0.95` only — see `env/kaggle/ENVIRONMENT_REPORT.md` v2 and `env/kaggle/evidence/env_verification_py312.json` (`12` evidence files intact).
- **Workspace & hash integrity:**
  - `docs/GlaucoTrust Master Plan.md` SHA-256: `C6E647394300E218F50857708625857E66F8916061DF829752E66D82B358819E` (unchanged)
  - `GlaucoTrust_Antigravity_Execution_Playbook.md` SHA-256: `E8B6B0865889CD423958BF8BACA905CD97C81F8FFABB6BA9BD1EF9CA6DA0CE43` (unchanged)
  - `D:\GlaucoTrust\data\raw\` item count: `0` (empty)

---

## Line-by-Line Audit Code Review & Fixes (`scripts/audit.py`)

| # | Area | Objective Defect Found | Fix Applied | Regression Test |
|---|---|---|---|---|
| 1 | `_pick_column` | Raw substring fallback (`cand in hl`) matched `"id"` inside `"Side"`, `"Width"`, `"Invalid"`, `"pat"` inside `"Path"`/`"Pattern"`. | Replaced with exact lowercase match → normalized match → token-boundary matching. | `test_column_and_filename_helpers_avoid_substring_false_positives` |
| 2 | `_normalize_patient_id` | Excel float IDs (`"1.0"`, `"42.0"`) failed `.isdigit()`. | Added `re.fullmatch(r"\d+(?:\.0+)?", core)` handling. | `test_column_and_filename_helpers_avoid_substring_false_positives` |
| 3 | `_infer_eye_from_filename` | Substring checks matched `"od"` in `"model"` and `"os"` in `"loss"`; ambiguous `od_os` names guessed `"OD"`. | Tokenize stem on non-alphanumeric delimiters; require exclusive `"od"` or `"os"` token. | `test_column_and_filename_helpers_avoid_substring_false_positives` |
| 4 | `read_xlsx_rows` | Omitted cell `r` attribute defaulted every cell to `"A1"` (column 0 overwrite). | Added sequential `next_col` fallback cursor. | Covered by existing XLSX reader path |
| 5 | `read_tabular_rows` | Extra CSV fields (`csv.DictReader` `list` value / `None` key) could raise `AttributeError`. | Skipped `None` keys and safely joined `list` values. | Existing CSV tests |
| 6 | `parse_clinical_records` | Empty `patient_id` with non-empty `Diagnosis` was not flagged as a parse error. | Appended explicit `"Missing patient ID"` error. | `test_parse_clinical_records_flags_missing_patient_id` |
| 7 | `validate_manifest_file` | Missed duplicate header names, empty `image_id`, empty `label_mapped` when `label_raw` is set, and orphan `label_mapped` without `label_raw`; hardcoded comma delimiter for raw header check. | Added `duplicate_columns`, `missing_image_id_rows`, strict `label_raw`↔`label_mapped` check, and `.tsv`/`.xlsx` header handling with unreadable-file `FAIL`. | `test_manifest_detects_missing_id_empty_label_mapped_and_dup_columns` |
| 8 | `audit_papila` | Scanned all subdirectories (including `HelpCode/` plots) causing false orphan/missing-contour failures; ignored `orphan_images` in `reconcile_ok`; didn't skip Excel `~$` lock files; substring directory checks; unextracted `PAPILA.zip` reported `FAIL` instead of `NOT RUN`. | Scoped `img_files` to `FundusImages/` when present (reporting external images separately); enforced `not orphan_images`; skipped `~$` files; matched directory names by exact path component; reported `NOT RUN` for unextracted archive-only state. | `test_papila_archive_only_and_fundus_scoping` |
| 9 | `audit_refuge1` | Checked only `training > 0` (did not verify `400/400/400` + `400` training masks); treated archive-only state as `FAIL`; bucketed unclassified files as `"other"`. | Aligned buckets (`training`, `offline_test`, `online_test`, `test_unclassified`, `unclassified`) and mask detection with `tools/verify_raw_datasets.py`; added `refuge1_subset_counts` check; reported `NOT RUN` for unextracted archives. | `test_refuge1_archive_only_and_subset_counts_and_nested_exclusions` |
| 10 | `audit_exclusions` | Checked only immediate children of `data/raw/`; missed nested excluded datasets/archives. | Recursive scan matching token-bounded `g1020`/`refuge2` on directory names and archive extensions (ignoring benign `.txt` notes). | `test_refuge1_archive_only_and_subset_counts_and_nested_exclusions` |
| 11 | `read_xlsx_rows` | Single-row header assumption failed on real PAPILA v2 3-row multi-level header (`Row 1` empty `A1`, `Row 2` sub-headers, `Row 3` `['ID']`, `Row 4+` data). | Added general 3-row header merge when `A1` & `A2` are empty and `Row 3` holds a single non-numeric label; keeps hard-fail when `ID` or `Diagnosis` is missing; zero hardcoded counts. | `test_papila_three_row_xlsx_header_and_missing_required_columns` |

*(Confirmed unchanged: `imagehash`/`pHash` absent per `D8`; `label_raw` preserved; `clinical_measurements_emitted: false`.)*

---

## Commands run and raw unedited output (tail)

### `2026-12-22` — `benchmark_d6.py` `sys.modules` Fix & Real PAPILA v2 CPU Discovery Check
```text
> D:\GlaucoTrust\.venv\Scripts\python.exe - [discover_papila_samples on D:\GlaucoTrust\data\raw\papila, CPU, no training]
{
  "total_patients_matched": 244,
  "benchmark_patients": 195,
  "benchmark_eyes": 390,
  "benchmark_class_counts": {
    "0": 269,
    "1": 69,
    "2": 52
  }
}
LEN_SAMPLES= 390
DISCOVER_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe -m py_compile scripts/benchmark_d6.py tests/unit/test_benchmark_d6.py
PY_COMPILE_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe -m ruff check scripts tests
All checks passed!
RUFF_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe -m pytest -q tests/unit
.....................                                                    [100%]
21 passed in 0.74s
PYTEST_EXIT=0
```

### `2026-12-22` — Real PAPILA v2 Verification (After 3-Row XLSX Header Fix)
```text
> D:\GlaucoTrust\.venv\Scripts\python.exe -m py_compile scripts/audit.py tests/unit/test_audit.py
PY_COMPILE_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe -m ruff check scripts tests
All checks passed!
RUFF_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe -m pytest -q tests/unit
....................                                                     [100%]
20 passed in 1.19s
PYTEST_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe scripts/audit.py --raw-root D:\GlaucoTrust\data\raw
{
  "timestamp_utc": "2026-12-22T03:23:36.797966+00:00",
  "python_version": "3.12.15",
  "raw_root": "D:\\GlaucoTrust\\data\\raw",
  "phash_deferred_to": "WP2 (docs/DECISIONS.md D8)",
  "overall_status": "BLOCKED",
  "checks": [
    {
      "name": "dataset_exclusions",
      "status": "PASS",
      "detail": "Excluded datasets absent (G1020 unavailable / REFUGE1-only fallback; REFUGE2 excluded per D2).",
      "evidence": {
        "g1020_status": "UNAVAILABLE (REFUGE1-only fallback applied per Master Plan \u00a74)",
        "refuge2_status": "EXCLUDED (per docs/DECISIONS.md D2)",
        "unexpected_present": {}
      }
    },
    {
      "name": "papila_version_checksum",
      "status": "PASS",
      "detail": "PAPILA.zip matches official v2 size and MD5.",
      "evidence": {
        "path": "D:\\GlaucoTrust\\data\\raw\\papila\\PAPILA.zip",
        "size_bytes": 590857635,
        "expected_size_bytes": 590857635,
        "md5": "7d73fc5157d44b221a62ed5a4baf3779",
        "expected_md5": "7d73fc5157d44b221a62ed5a4baf3779",
        "sha256": "15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D"
      }
    },
    {
      "name": "papila_images",
      "status": "PASS",
      "detail": "Checked 488 image(s): 488 readable, 0 corrupt.",
      "evidence": {
        "total": 488,
        "readable": 488,
        "corrupt": [],
        "scoped_to_fundus_images_dir": true,
        "extra_images_outside_fundus_dir_count": 488
      }
    },
    {
      "name": "papila_reconciliation",
      "status": "PASS",
      "detail": "Reconciled 244 patients / 488 eyes with raw class counts {'2': 68, '1': 87, '0': 333} and complete annotations.",
      "evidence": {
        "unique_patients": 244,
        "expected_patients": 244,
        "total_eye_records": 488,
        "expected_eyes": 488,
        "class_counts_raw": {
          "2": 68,
          "1": 87,
          "0": 333
        },
        "expected_class_counts_raw": {
          "0": 333,
          "1": 87,
          "2": 68
        },
        "label_map": {
          "0": "healthy",
          "1": "glaucoma",
          "2": "suspect"
        },
        "pairing": {
          "unique_patients": 244,
          "total_records": 488,
          "missing_od_patients": [],
          "missing_os_patients": [],
          "duplicate_patient_eye_pairs": [],
          "invalid_eye_values": [],
          "all_paired_ok": true
        },
        "parse_errors": [],
        "missing_images_for_records": [],
        "orphan_images_without_record": [],
        "contour_file_count": 1963,
        "missing_contour_count": 0,
        "missing_contour_samples": [],
        "clinical_measurements_emitted": false
      }
    },
    {
      "name": "refuge1_presence",
      "status": "BLOCKED",
      "detail": "REFUGE1 directory missing or empty at D:\\GlaucoTrust\\data\\raw\\refuge1 (awaiting D1 human registration & download).",
      "evidence": null
    },
    {
      "name": "d6_classifier_benchmark",
      "status": "NOT RUN",
      "detail": "EfficientNet-B0 FP32 benchmark not executed (requires real datasets & Tesla T4).",
      "evidence": null
    }
  ]
}
AUDIT_EXIT=2
```

### Earlier Real-Data Run — `FAIL` (Preserved as History, `2026-12-22T03:20:08Z`)
```text
> D:\GlaucoTrust\.venv\Scripts\python.exe scripts/audit.py --raw-root D:\GlaucoTrust\data\raw
overall_status: "FAIL" (AUDIT_EXIT=1)
papila_version_checksum: PASS (590857635 B, MD5 7d73fc5157d44b221a62ed5a4baf3779, SHA-256 15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D)
papila_images: PASS (488 readable, 0 corrupt, extra_images_outside_fundus_dir_count: 488)
papila_reconciliation: FAIL
  unique_patients: 0, total_eye_records: 0, class_counts_raw: {}
  parse_errors:
    - "Clinical file patient_data_od.xlsx missing required ID/diagnosis columns (found headers: ['', 'Age', 'Gender', 'Diagnosis', 'Refractive_Defect', 'Phakic/Pseudophakic', 'IOP', 'Pachymetry', 'Axial_Length', 'VF_MD'])"
    - "Clinical file patient_data_os.xlsx missing required ID/diagnosis columns (found headers: ['', 'Age', 'Gender', 'Diagnosis', 'Refractive_Defect', 'Phakic/Pseudophakic', 'IOP', 'Pachymetry', 'Axial_Length', 'VF_MD'])"
  contour_file_count: 1963, missing_contour_count: 0
refuge1_presence: BLOCKED
d6_classifier_benchmark: NOT RUN
```
*(Root cause: single-row header assumption did not match PAPILA v2's 3-row XLSX header. Fixed in `scripts/audit.py` without changing counts, labels, or thresholds.)*

### Task 1 — Read-only status (`2026-12-21`)
```text
> git status
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean

> git branch --show-current
main

> git log -n 5 --oneline --decorate
57fa9b6 (HEAD -> main, origin/main) chore(wp0): verify on Python 3.12.15, harden audit.py, prepare D6 benchmark
8d75f1e feat(wp0): add read-only audit script, unit tests, and partial WP0 report
6448a3e docs(reports): add final technical review for dataset acquisition automation (1e8b280)
1e8b280 chore(data-prep): add hardened PAPILA v2 downloader, raw dataset validator, and closeout docs
fb128ce docs(reports): add decision approval and registration report for eb533d0

> git diff --stat
(no output)

> Get-ChildItem -Force -Recurse D:\GlaucoTrust\data\raw
(empty - 0 items)
```

*(Flagged items outside strict initial `D7` file list — NOT reverted or deleted: `scripts/benchmark_d6.py` & `tests/unit/test_benchmark_d6.py` committed in `57fa9b6` per prior explicit WP0 Task 3 authorization; `tools/download_papila_v2.py` & `tools/verify_raw_datasets.py` committed in `1e8b280`; gitignored local CPU venv `D:\GlaucoTrust\.venv\`; new authorized `reports/WP1_DECISION_PROPOSALS.md`.)*

### Prior Python 3.12.15 verification evidence (`57fa9b6`, unchanged code/tests)
```text
> D:\GlaucoTrust\.venv\Scripts\python.exe -c "import sys, platform; print(sys.executable); print(platform.python_version())"
D:\GlaucoTrust\.venv\Scripts\python.exe
3.12.15

> D:\GlaucoTrust\.venv\Scripts\python.exe -m py_compile scripts/audit.py scripts/benchmark_d6.py tests/unit/test_audit.py tests/unit/test_benchmark_d6.py tools/download_papila_v2.py tools/verify_raw_datasets.py
PY_COMPILE_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe -m ruff check scripts tests
All checks passed!
RUFF_WP0_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe -m ruff check tools
UP017 [*] Use `datetime.UTC` alias
   --> tools\verify_raw_datasets.py:345:39
Found 1 error.
[*] 1 fixable with `--fix`.
RUFF_TOOLS_EXIT=1

> D:\GlaucoTrust\.venv\Scripts\python.exe -m pytest -q tests/unit
...................                                                      [100%]
19 passed in 0.72s
PYTEST_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\python.exe scripts/audit.py --raw-root D:\GlaucoTrust\data\raw
{
  "timestamp_utc": "2026-12-21T13:18:32.175777+00:00",
  "python_version": "3.12.15",
  "raw_root": "D:\\GlaucoTrust\\data\\raw",
  "phash_deferred_to": "WP2 (docs/DECISIONS.md D8)",
  "overall_status": "BLOCKED",
  "checks": [
    {
      "name": "dataset_exclusions",
      "status": "PASS",
      "detail": "Excluded datasets absent (G1020 unavailable / REFUGE1-only fallback; REFUGE2 excluded per D2).",
      "evidence": {
        "g1020_status": "UNAVAILABLE (REFUGE1-only fallback applied per Master Plan \u00a74)",
        "refuge2_status": "EXCLUDED (per docs/DECISIONS.md D2)",
        "unexpected_present": {}
      }
    },
    {
      "name": "papila_presence",
      "status": "BLOCKED",
      "detail": "PAPILA directory not found at D:\\GlaucoTrust\\data\\raw\\papila (awaiting D1 human download).",
      "evidence": null
    },
    {
      "name": "papila_version_checksum",
      "status": "NOT RUN",
      "detail": "PAPILA.zip not present; SHA-256/MD5 not yet computed.",
      "evidence": null
    },
    {
      "name": "papila_reconciliation",
      "status": "NOT RUN",
      "detail": "244-patient / 488-eye reconciliation not yet executed (data missing).",
      "evidence": null
    },
    {
      "name": "refuge1_presence",
      "status": "BLOCKED",
      "detail": "REFUGE1 directory missing or empty at D:\\GlaucoTrust\\data\\raw\\refuge1 (awaiting D1 human registration & download).",
      "evidence": null
    },
    {
      "name": "d6_classifier_benchmark",
      "status": "NOT RUN",
      "detail": "EfficientNet-B0 FP32 benchmark not executed (requires real datasets & Tesla T4).",
      "evidence": null
    }
  ],
  "papila": {
    "directory": "D:\\GlaucoTrust\\data\\raw\\papila",
    "expected_doi": "10.6084/m9.figshare.14798004.v2"
  },
  "refuge1": {
    "directory": "D:\\GlaucoTrust\\data\\raw\\refuge1",
    "expected_per_subset": 400
  }
}
AUDIT_EXIT=2
```

*(Note: Master Plan SHA-256 `C6E647394300E218F50857708625857E66F8916061DF829752E66D82B358819E` and Execution Playbook SHA-256 `E8B6B0865889CD423958BF8BACA905CD97C81F8FFABB6BA9BD1EF9CA6DA0CE43` unchanged.)*

### Prior acquisition-tool outputs (`57fa9b6`, Python `3.12.15`, read-only)
```text
> D:\GlaucoTrust\.venv\Scripts\python.exe tools/download_papila_v2.py
REFUSED: Pass --i-verified-official-licence only after personally verifying the official PAPILA v2 licence information at https://figshare.com/articles/dataset/PAPILA/14798004/2 (this flag records human verification, not automated term acceptance).
DL_REFUSE_EXIT=2

> D:\GlaucoTrust\.venv\Scripts\python.exe tools/verify_raw_datasets.py --raw-root D:\GlaucoTrust\data\raw
{
  "timestamp_utc": "2026-12-21T13:17:51.991447+00:00",
  "raw_root": "D:\\GlaucoTrust\\data\\raw",
  "mode": "read_only_validation",
  "excluded_dataset_warnings": {},
  "papila": { "directory": "D:\\GlaucoTrust\\data\\raw\\papila", "exists": false, "status": "missing" },
  "refuge1": { "directory": "D:\\GlaucoTrust\\data\\raw\\refuge1", "exists": false, "status": "missing" }
}
VERIFY_EMPTY_EXIT=0

> [scratch temp verification of tools/verify_raw_datasets.py under Python 3.12.15 — cleaned up immediately]
EXIT= 2
EXCLUDED= ['g1020', 'refuge2']
PAPILA_DIRS_OK= True
PAPILA_UNSAFE_ZIP_DETECTED= True
PAPILA_CORRUPT_ZIP_DETECTED= True
PAPILA_MISSING_CONTOURS= 0
REFUGE1_FUNDUS= {'training': 1, 'offline_test': 1, 'online_test': 1, 'test_unclassified': 0, 'unclassified': 0}
REFUGE1_TRAIN_MASK_VALS= [0, 128, 255]
```

*(Note: Initial `ruff 0.17.8` check caught 4 `UP017` `datetime.UTC` items and 1 `RUF046` unnecessary `int(round(...))` in `scripts/audit.py` and `scripts/benchmark_d6.py`, all resolved cleanly with `RUFF_WP0_EXIT=0`. The 1 `UP017` notice in committed `tools/verify_raw_datasets.py:345` was left untouched to avoid churning commit `1e8b280`.)*

---

## Each pass criterion: PASS / FAIL with evidence file

*(Using `PASS / FAIL / BLOCKED / NOT RUN` status labels per `D15`.)*

| Criterion | Status | Evidence File / Reason |
|---|---|---|
| Local Python `3.12.15` verification (`py_compile`, `ruff`, `pytest`) | **`PASS`** | `D:\GlaucoTrust\.venv\Scripts\python.exe` (`3.12.15`); `PY_COMPILE_EXIT=0`, `RUFF_EXIT=0`, `21 passed in 0.74s` |
| WP0 audit script reviewed & hardened (`scripts/audit.py`, SHA-256 only per `D8`) | **`PASS`** | `scripts/audit.py` (11 defects/quirks fixed incl. 3-row XLSX header; no `imagehash`; `label_raw` preserved) |
| WP0 unit tests (`16` audit + `5` benchmark guard/discovery tests, `tmp_path` only) | **`PASS`** | `tests/unit/test_audit.py`, `tests/unit/test_benchmark_d6.py` (`21 passed in 0.74s`) |
| `D6` benchmark execution script prepared (`scripts/benchmark_d6.py`) | **`PASS`** *(prepared + CPU discovery `244/195/390`)* / **`NOT RUN`** *(GPU execution)* | `scripts/benchmark_d6.py` (`sys.modules` fix verified on real PAPILA v2: `244` matched / `195` patients / `390` eyes, `{"0": 269, "1": 69, "2": 52}`); GPU run still `NOT RUN` |
| Acquisition & validation tools verified under Python `3.12.15` | **`PASS`** | `tools/download_papila_v2.py` downloaded & verified official v2; `tools/verify_raw_datasets.py` confirmed `crc_ok: true`, `unsafe_members: []` |
| Dataset exclusion check (`G1020` unavailable / `REFUGE2` excluded) | **`PASS`** | `scripts/audit.py` output (`unexpected_present: {}`) |
| Prior-art review & differences recorded (Wundram et al., MIDL 2024) | **`PASS`** | `reports/PRIOR_ART_REVIEW.md` (16 PDF pages + GitHub code reviewed) |
| Kaggle Python `3.12.15` Tesla T4 environment verified | **`PASS`** | `env/kaggle/ENVIRONMENT_REPORT.md` v2, `env/kaggle/evidence/env_verification_py312.json` |
| WP1 decision proposals documented (`D9`, `D14`, `D11` — all `PROPOSED`) | **`PASS`** | `reports/WP1_DECISION_PROPOSALS.md` (`docs/DECISIONS.md` `D1–D15` NOT modified) |
| PAPILA v2 official terms confirmed by human (`D1`) | **`PASS`** | Human confirmed **`PERMITTED`** under **GPL 3.0** (`2026-12-22`); note ZIP has no `LICENSE` file & `README.md` reads `# PAPILAv1.1` |
| Actual PAPILA v2 archive checksums (SHA-256 / MD5 / size) | **`PASS`** | `590,857,635` B, MD5 `7d73fc5157d44b221a62ed5a4baf3779`, SHA-256 `15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D` |
| 244 patients / 488 eyes / `333-87-68` reconciliation on real PAPILA v2 | **`PASS`** | `scripts/audit.py` `2026-12-22T03:23:36Z` (`244` / `488` / `{0: 333, 1: 87, 2: 68}`, `0` corrupt, `0` missing contours) |
| PAPILA `11` `" 2.txt"` duplicate contour copies (`D16`) | **`PASS`** | `docs/DECISIONS.md` `D16` (`CRLF` vs `LF` only, `0` point diffs; keep originals, ignore `" 2.txt"`, none deleted/renamed) |
| REFUGE1 registration, terms & download (`400`/`400`/`400`, `D1`/`D2`) | **`BLOCKED`** | `data/raw/refuge1/` missing; truthful non-anonymous registration & download pending |
| `D6` EfficientNet-B0 one-epoch FP32 benchmark & `60 GPU-h` rule applied | **`NOT RUN`** | Deferred until human go-ahead on Kaggle (private dataset + T4); **zero synthetic timings invented** |
| Kaggle UI weekly GPU quota check (`30 h` docs vs `6 h` API, `D3`) | **`BLOCKED`** | Latest API `21600s` (`5.624 h` left, `2026-12-21`); UI check pending |
| **G0 gate readiness** | **`BLOCKED`** | **NOT ready for G0 until `REFUGE1`, `D3` quota check, and `D6` benchmark finish** |

---

## `D6` Benchmark Script Status (`scripts/benchmark_d6.py` — `PREPARED / NOT RUN`)

*(No synthetic GPU benchmark executed; no timings invented; `135` runs NOT reduced; zero Kaggle GPU quota consumed.)*

- **Guards enforced in code:** Python `3.12.x` required; `--precision fp32` default; `--precision amp_fp16` refused (`exit 2`) unless `--approve-amp` is passed (`D10`); missing/empty `--data-dir` refused (`exit 2`).
- **Measured when authorized real PAPILA + T4 are available:** `timm` `efficientnet_b0`, `384 × 384`, batch `16`, real `DataLoader` + Master Plan §5.1 augmentations + ImageNet norm, D10 balanced weights `N / (3 × n_c)`, AdamW `weight_decay=1e-4`, seed `42`, `torch.cuda.synchronize()`, peak VRAM (`head` + `full`), `1` head-only epoch (`lr=1e-3`) + `1` unfrozen epoch (`lr=1e-4`).
- **Projection formula (`compute_projection`):** `135 × (5 × t_head + 40 × t_full) / 3600` (`KEEP_135_RUNS` if `<= 60.0` GPU h, else `REDUCE_TO_90_RUNS`).
- **Execution command on Kaggle (once real PAPILA is uploaded/mounted and approved):**
  `bash env/kaggle/run_py312.sh scripts/benchmark_d6.py --data-dir /path/to/papila --precision fp32 --output /tmp/d6_benchmark_fp32.json`

---

## Prior-Art Integration Summary (Wundram et al., MIDL 2024)

Full 16-page PDF + public code review already completed in `reports/PRIOR_ART_REVIEW.md` (`PMLR 250:1725–1740`; `annawundram/glaucoma-diagnosis-pipeline` has no `LICENSE` file — no code copied). **No novelty is claimed.**

- **Similarities:** Two-stage ROI crop → OD/OC segmentation → clinical anatomy feature → `LogisticRegression`; treats segmentation variability as informative; compares against visual CNN baseline and expert disagreement; rejects clinical diagnostic claims.
- **Differences:** Binary vs **3-class** (`Healthy` / `Glaucoma` / `Suspect`); Chákṣu in-domain segmenter vs **strict external-only** (`REFUGE1` only); probabilistic models + **RTC** vs deterministic U-Net + **$K=16$ TTA vCDR**; standalone anatomy vs late fusion with `efficientnet_b0` logits, **C1** 20-perm patient-level shuffle, **R1** referral, **R2** corruptions, calibration, Grad-CAM, and 2,000-resample patient-level bootstrap.
- **Key empirical caution (Table 1):** Probabilistic uncertainty improved **RTC** AUROC (`0.857 → 0.899`) **but NOT CDR alone** (`0.888` det. U-Net vs `0.869–0.890` probabilistic).

---

## Run IDs and config hashes
- `none` (no training or benchmark run executed; no real dataset present).

## Deviations
1. **Schedule slippage (`D15`):** Execution date is `2026-12-21`, past Master Plan WP0 dates (`7–13 Dec 2026`). Master Plan dates untouched; re-baseline pending `D3`.
2. **`D7` extra file — `reports/WP1_DECISION_PROPOSALS.md`:** Authorized explicitly by human as one extra documentation-only WP0 file (`PROPOSED` items for `D9`, `D14`, `D11`; `docs/DECISIONS.md` left untouched). Revised `2026-12-22` per human review:
   - `D14`: `class_order` set to `["healthy", "glaucoma", "suspect"]` (index = PAPILA raw code `0, 1, 2`) everywhere, including the JSON example; `"Normal"` is UI display text only.
   - `D9`: one unified rule — quality-rejected or localisation-failed eye enters `"rejected_no_pred"` column, counts as a false negative for its true class, never receives a predicted class; risk-coverage/AURC rank at lowest confidence (`0.0`) with **tie-averaging only** for confidence ties.
   - `D11`: section `C` — `Dice = 0` and `IoU = 0` apply only when predicted structure is empty or localisation failed; non-empty masks failing §5.2 validity (`outside > 0.05`, disc touching crop border) keep their computed `Dice` and `IoU`, with `vCDR` undefined (`n_vcdr_undefined`), counted against `valid_rate`, listed by `image_id`, and never dropped silently.
   - `D14` `policy.yaml`: `review_bounds_source` set to `"run_train_fundus_mask_p01_p99"` (*"training images of the run that built this bundle"*, covering both CV runs and the all-PAPILA demo refit).
3. **`D7` prior file additions (`57fa9b6`):** `scripts/benchmark_d6.py` and `tests/unit/test_benchmark_d6.py` added per explicit prior WP0 continuation Task 3 authorization (benchmark script preparation only — no training pipeline or WP1 code).
4. **`D8` alignment:** `pHash` duplicate detection intentionally omitted from `scripts/audit.py` and deferred to WP2 per Master Plan §9.
5. **Informational lint note in `tools/`:** `tools/verify_raw_datasets.py:345` emits 1 `UP017` notice under `ruff 0.17.8` (`datetime.UTC`); left unmodified to preserve commit `1e8b280` unchanged.
6. **Report status labels (`D15`):** Uses `PASS / FAIL / BLOCKED / NOT RUN`.

## Not done / problems
- Real **REFUGE1** archives not downloaded (`data/raw/refuge1/` missing) and truthful non-anonymous registration pending (`D1`/`D2`).
- `D6` EfficientNet-B0 FP32 Tesla T4 benchmark **`NOT RUN`** (nothing run on Kaggle yet; awaiting human go-ahead).
- Kaggle UI weekly quota discrepancy (`30 h` official docs vs `6 h` / `21600s` API) unresolved (`D3`).
- `PAPILA.zip` has no `LICENSE` file inside and its `README.md` reads `# PAPILAv1.1` (downloaded from official Figshare v2 `10.6084/m9.figshare.14798004.v2`).
- `tests/unit/*.py` uses temporary synthetic fixtures only; zero synthetic outputs placed in `reports/`.

## Questions for the human
1. Complete **REFUGE1** truthful non-anonymous registration & download (`D1`/`D2`) and the Kaggle UI **Settings → Quotas / Active Events** check (`D3`).
2. Confirm when you are ready to upload `PAPILA.zip` as a **private** Kaggle dataset and run `scripts/benchmark_d6.py` (`--precision fp32`, now unblocked on the 3-row XLSX header via `scripts/audit.py`).
3. Before WP1/WP3 (not blocking WP0), review/approve the **`PROPOSED`** items in `reports/WP1_DECISION_PROPOSALS.md`.
