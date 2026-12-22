# GlaucoTrust — WP0 Report (G0 APPROVED — Conditional: REFUGE1 Pending Before WP3)

WP / commit: WP0 / G0 APPROVED (conditional: REFUGE1 D1/D2 must be resolved before any WP3 work; D9 & D14 approved; D11 remains PROPOSED) / prior HEAD f09d697

> **G0 DECISION (`2026-12-22`):** **G0 is `APPROVED` (conditional)** — see `docs/DECISIONS.md` **`D17`**. Mandatory condition: **`REFUGE1` (`D1`/`D2`) is still pending and must be resolved before any WP3 work.** WP1 only is authorized. `D11` stays **`PROPOSED`** in `reports/WP1_DECISION_PROPOSALS.md`.

---

## Files changed
- `reports/d6_benchmark_fp32.json` (new — verbatim downloaded output from private Kaggle T4 kernel `bharadwajakshith/glaucotrust-d6-benchmark-fp32` v1, commit `d0f9585`, SHA-256 `2168B73DB727E09BD4C45A04637A0ADBAF905EB51D6048839AD82BB17A7612ED`)
- `reports/WP0.md` (updated with Kaggle kernel version, privacy verification, pre/post GPU quota, raw `D6` FP32 output, `projected_gpu_hours`, and `KEEP_135_RUNS` compute-rule branch)
- *(Previously committed: `d0f9585` `scripts/benchmark_d6.py` + `tests/unit/test_benchmark_d6.py`; `d58cc66` `docs/DECISIONS.md` `D16` + `scripts/audit.py` + `tests/unit/test_audit.py`; `27cc1cc` `reports/WP1_DECISION_PROPOSALS.md`.)*
- **Untouched:** `docs/GlaucoTrust Master Plan.md`, `GlaucoTrust_Antigravity_Execution_Playbook.md`, `docs/DECISIONS.md`, all code/tests, `tools/`, `env/kaggle/evidence/`, all raw files in `data/raw/papila/` (gitignored). No WP1 code, no AMP run, no credentials committed.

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

### `2026-12-22` — `D6` FP32 Benchmark on Kaggle Tesla T4 (Private Kernel v1, Commit `d0f9585`)
- **Private dataset:** `bharadwajakshith/glaucotrust-papila-v2-private` (`is_private=True`, `license=GPL 3`, `UNAUTH_HTTP=404`, `status=ready`, uploaded with `-t --keep-tabular` so `.xlsx` files stayed untouched)
- **Private kernel:** `bharadwajakshith/glaucotrust-d6-benchmark-fp32` (**version `1`**, `is_private=True`, `UNAUTH_KERNEL_HTTP=404`, `kernel_type=script`, `accelerator=NvidiaTeslaT4`, `timeout=3600s`, `enable_internet=True`, checked out `d0f9585`)
- **Running sessions before launch:** `0` running (`19 COMPLETE`; `notebookd782165caf` returned `404` on status API)
- **GPU quota (before → after):**
  - Before: `{"quotaRefreshTime": "2026-12-26T00:00:00.000Z", "gpuQuota": {"timeUsed": "1355.104s", "timeReserved": "0s", "totalTimeAllowed": "108000s", "minimumTimeAllowed": "108000s", "isPayToScaleEnabled": false, "hasEverRun": true}}` (`30.000 h/week` total; **`29.624 h` remaining** — prior `21600s` / `6 h` API discrepancy is now resolved!)
  - After: `{"quotaRefreshTime": "2026-12-26T00:00:00.000Z", "gpuQuota": {"timeUsed": "1509.647s", "timeReserved": "0s", "totalTimeAllowed": "108000s", "minimumTimeAllowed": "108000s", "isPayToScaleEnabled": false, "hasEverRun": true}}` (`+154.543s` ≈ `2.58 min` consumed; **`29.581 h` remaining**)
- **Compute rule branch (Master Plan §6 line 120 / `D3` / `D6`):**
  - **`projected_gpu_hours = 33.47141203293742`** (`<= 60.0` GPU hours) → **`KEEP_135_RUNS`** (retain all three outer split seeds **`11, 22, 33`** — **`135` classifier runs total**).
  - *Cold-cache note:* `t_head` (`53.2996 s`, peak VRAM `674.66 MiB`) ran first on cold `/kaggle/input` filesystem cache while `t_full` (`15.6518 s`, peak VRAM `4,123.85 MiB`) ran second on warm cache. Even using the inflated raw `t_head`, the conservative projection is `33.47 h <= 60.0 h` (no rerun needed). Note that `33.47 h` slightly exceeds one `30 h` weekly Kaggle quota (~`1.12` weeks).

```text
> kaggle kernels status bharadwajakshith/glaucotrust-d6-benchmark-fp32
bharadwajakshith/glaucotrust-d6-benchmark-fp32 has status "KernelWorkerStatus.COMPLETE"

> reports/d6_benchmark_fp32.json (verbatim, SHA-256 2168B73DB727E09BD4C45A04637A0ADBAF905EB51D6048839AD82BB17A7612ED)
{
  "timestamp_utc": "2026-12-22T03:56:55.019561+00:00",
  "status": "COMPLETED",
  "python_executable": "/opt/glaucotrust-py312/bin/python",
  "python_version": "3.12.15",
  "torch_version": "2.11.0+cu130",
  "cuda_version": "13.0",
  "timm_version": "1.0.32",
  "gpu_name": "Tesla T4",
  "gpu_vram_gib": 14.56,
  "model": "efficientnet_b0",
  "pretrained": true,
  "precision": "fp32",
  "amp_approved_flag_passed": false,
  "image_size": 384,
  "batch_size": 16,
  "num_workers": 2,
  "seed": 42,
  "warmup_batches_excluded_from_timing": 2,
  "data": {
    "total_patients_matched": 244,
    "benchmark_patients": 195,
    "benchmark_eyes": 390,
    "benchmark_class_counts": {
      "0": 269,
      "1": 69,
      "2": 52
    }
  },
  "timing": {
    "t_head_seconds": 53.2996,
    "head_batches": 25,
    "head_peak_vram_mib": 674.66,
    "t_full_seconds": 15.6518,
    "full_batches": 25,
    "full_peak_vram_mib": 4123.85
  },
  "projection": {
    "formula": "135 * (5 * t_head + 40 * t_full) / 3600",
    "runs": 135,
    "head_epochs": 5,
    "full_epochs": 40,
    "t_head_seconds": 53.299551517000054,
    "t_full_seconds": 15.651830748999942,
    "projected_seconds_per_run": 892.5709875449979,
    "projected_total_seconds": 120497.08331857472,
    "projected_gpu_hours": 33.47141203293742,
    "threshold_hours": 60.0,
    "decision": "KEEP_135_RUNS"
  },
  "notes": [
    "Single-epoch measurement uses full real PAPILA FundusImages resize/augment/DataLoader pipeline.",
    "Classifier training uses localiser crops in WP4; timing assumes identical 384x384 input tensor size.",
    "Do NOT reduce 135 runs unless measured FP32 projection exceeds 60.0 GPU hours."
  ]
}
```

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
| `D6` benchmark execution script prepared (`scripts/benchmark_d6.py`) | **`PASS`** | `scripts/benchmark_d6.py` (Python `3.12` guard, FP32 primary, `--approve-amp` gate, real-data-only guard) |
| Acquisition & validation tools verified under Python `3.12.15` | **`PASS`** | `tools/download_papila_v2.py` downloaded & verified official v2; `tools/verify_raw_datasets.py` confirmed `crc_ok: true`, `unsafe_members: []` |
| Dataset exclusion check (`G1020` unavailable / `REFUGE2` excluded) | **`PASS`** | `scripts/audit.py` output (`unexpected_present: {}`) |
| Prior-art review & differences recorded (Wundram et al., MIDL 2024) | **`PASS`** | `reports/PRIOR_ART_REVIEW.md` (16 PDF pages + GitHub code reviewed) |
| Kaggle Python `3.12.15` Tesla T4 environment verified | **`PASS`** | `env/kaggle/ENVIRONMENT_REPORT.md` v2, `env/kaggle/evidence/env_verification_py312.json` |
| WP1 decision proposals documented (`D9`, `D14`, `D11`) | **`PASS`** | **`D9` and `D14` `APPROVED` (`2026-12-22`, copied into `docs/DECISIONS.md`); `D11` remains `PROPOSED` in `reports/WP1_DECISION_PROPOSALS.md`** |
| PAPILA v2 official terms confirmed by human (`D1`) | **`PASS`** | Human confirmed **`PERMITTED`** under **GPL 3.0** (`2026-12-22`); note ZIP has no `LICENSE` file & `README.md` reads `# PAPILAv1.1` |
| Actual PAPILA v2 archive checksums (SHA-256 / MD5 / size) | **`PASS`** | `590,857,635` B, MD5 `7d73fc5157d44b221a62ed5a4baf3779`, SHA-256 `15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D` |
| 244 patients / 488 eyes / `333-87-68` reconciliation on real PAPILA v2 | **`PASS`** | `scripts/audit.py` `2026-12-22T03:23:36Z` (`244` / `488` / `{0: 333, 1: 87, 2: 68}`, `0` corrupt, `0` missing contours) |
| PAPILA `11` `" 2.txt"` duplicate contour copies (`D16`) | **`PASS`** | `docs/DECISIONS.md` `D16` (`CRLF` vs `LF` only, `0` point diffs; keep originals, ignore `" 2.txt"`, none deleted/renamed) |
| REFUGE1 registration, terms & download (`400`/`400`/`400`, `D1`/`D2`) | **`BLOCKED`** | `data/raw/refuge1/` missing; truthful non-anonymous registration & download pending |
| `D6` EfficientNet-B0 one-epoch FP32 benchmark & `60 GPU-h` rule applied | **`PASS`** | `reports/d6_benchmark_fp32.json` (`33.47 h <= 60.0 h` → **`KEEP_135_RUNS`**, seeds `11, 22, 33`; kernel v1, commit `d0f9585`, `FP32`, no AMP) |
| Kaggle weekly GPU quota check (`D3`) | **`PASS`** | Live API now reports `totalTimeAllowed: "108000s"` = **`30.000 h/week`** (`29.581 h` remaining after benchmark; prior `6 h` discrepancy resolved) |
| **G0 gate readiness** | **`PASS` *(conditional)*** | **`APPROVED` (`2026-12-22`, `docs/DECISIONS.md` `D17`)** — condition: **`REFUGE1` (`D1`/`D2`) must be resolved before any WP3 work** |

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
- `D6` FP32 benchmark: Kaggle kernel `bharadwajakshith/glaucotrust-d6-benchmark-fp32` **version `1`** (private, `NvidiaTeslaT4`, `timeout=3600s`), git commit `d0f95858fa51db3030c6b4a314d4182406881aa4`, dataset `bharadwajakshith/glaucotrust-papila-v2-private` (private, `GPL 3`), output `reports/d6_benchmark_fp32.json` (SHA-256 `2168B73DB727E09BD4C45A04637A0ADBAF905EB51D6048839AD82BB17A7612ED`).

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
- `PAPILA.zip` has no `LICENSE` file inside and its `README.md` reads `# PAPILAv1.1` (downloaded from official Figshare v2 `10.6084/m9.figshare.14798004.v2`).
- `D6` `t_head` (`53.2996 s`) ran on cold `/kaggle/input` filesystem cache while `t_full` (`15.6518 s`) ran warm; even with cold-cache `t_head`, projected compute is `33.47 h <= 60.0 h` (`KEEP_135_RUNS`). Projected `33.47 h` spans ~`1.12` weekly `30 h` Kaggle quotas.
- `tests/unit/*.py` uses temporary synthetic fixtures only; zero synthetic outputs placed in `reports/`.

## Questions for the human
1. Complete **REFUGE1** truthful non-anonymous registration & download (`D1`/`D2`) to unblock the remaining WP0 prerequisite before **G0**.
2. Rotate the Kaggle API token shared in chat during this session (recommended security hygiene).
3. Before WP1/WP3 (not blocking WP0), review/approve the **`PROPOSED`** items in `reports/WP1_DECISION_PROPOSALS.md`.
