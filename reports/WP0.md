# GlaucoTrust — WP0 Report (Dataset-Independent Implementation Complete; Data-Dependent Checks Pending)

```text
WP / commit: WP0 (partial — dataset-independent implementation only) / prior HEAD 6448a3e (this commit adds scripts/audit.py, tests/unit/test_audit.py, reports/WP0.md)
```

> **IMPORTANT:** **WP0 is NOT complete and G0 is NOT ready.** Missing real datasets, unconfirmed human dataset permissions, archive checksums, 244-patient/488-eye reconciliation, and the D6 Tesla T4 benchmark remain **`BLOCKED`** or **`NOT RUN`**.

---

## Files changed
- `scripts/audit.py` (new — WP0 read-only audit script; no `imagehash`/`pHash` per `D8`; never emits clinical measurements as model inputs)
- `tests/unit/test_audit.py` (new — 10 unit tests using `pytest` `tmp_path` synthetic fixtures ONLY; never written to `reports/`)
- `reports/WP0.md` (new — this report)

*(No model code, no WP1 files, no Master Plan/Playbook edits, no datasets, no checkpoints.)*

---

## Pre-Flight Summary (`2026-12-21`)
- **Git:** `D:/GlaucoTrust`, branch `main`, clean working tree at HEAD `6448a3e`.
- **Local Python runtime (used for CPU unit tests):** `Python 3.14.5` (`PIL: True`, `openpyxl: False` [handled via stdlib XLSX reader in `scripts/audit.py`], `pandas: True`, `pytest: True`, `ruff: True`).
- **Verified GPU runtime (for data-dependent benchmark & training):** Kaggle isolated **`Python 3.12.15`**, `torch 2.11.0+cu130`, `torchvision 0.26.0+cu130`, `2 × Tesla T4` (`14.56 GiB` each), `opencv-python-headless 5.1.0.95` only — recorded in `env/kaggle/ENVIRONMENT_REPORT.md` v2 (`env/kaggle/evidence/env_verification_py312.json`, `env/kaggle/run_py312.sh`). **Not re-run remotely during this dataset-independent step to avoid unnecessary Kaggle quota burn.**
- **Existing tools & dirs:** `tools/download_papila_v2.py` (`6,647 B`), `tools/verify_raw_datasets.py` (`14,393 B`), `data/raw/` (empty), `data/manifests/` (empty), `data/splits/` (empty).

---

## Commands run and raw unedited output (tail)

```text
> py -m py_compile scripts/audit.py tests/unit/test_audit.py
PY_COMPILE_EXIT=0

> py -m ruff check scripts/audit.py tests/unit/test_audit.py
All checks passed!
RUFF_EXIT=0

> py -m pytest -q tests/unit/test_audit.py
..........                                                               [100%]
10 passed in 0.35s
PYTEST_EXIT=0

> py scripts/audit.py --raw-root D:\GlaucoTrust\data\raw
{
  "timestamp_utc": "2026-12-21T13:11:12.144288+00:00",
  "python_version": "3.14.5",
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
    "directory": "D:\\GlaucoTrust\\data\\raw\\refuge1"
  }
}
AUDIT_EXIT=2
```

*(Note: Initial `ruff` caught unused `import sys` in `scripts/audit.py`; removed and re-verified cleanly with `RUFF_EXIT=0`.)*

---

## Each pass criterion (`PASS / FAIL / BLOCKED / NOT RUN` per `D15`)

| Criterion | Status | Evidence File / Reason |
|---|---|---|
| WP0 audit script implemented (`scripts/audit.py`, SHA-256 only per `D8`) | **`PASS`** | `scripts/audit.py` (committed; `py_compile` exit `0`, `ruff` exit `0`, no `imagehash` import) |
| WP0 unit tests (10 synthetic tests in `tmp_path` only) | **`PASS`** | `tests/unit/test_audit.py` (`10 passed in 0.35s`) |
| Dataset exclusion check (G1020 unavailable / REFUGE2 excluded) | **`PASS`** | `scripts/audit.py` output above (`unexpected_present: {}`) |
| Prior-art review & differences recorded (Wundram et al., MIDL 2024) | **`PASS`** | `reports/PRIOR_ART_REVIEW.md` (16 PDF pages + GitHub code reviewed; summarized below) |
| Kaggle Python 3.12.15 Tesla T4 environment verified | **`PASS`** | `env/kaggle/ENVIRONMENT_REPORT.md` v2, `env/kaggle/evidence/env_verification_py312.json` |
| PAPILA v2 official terms confirmed by human (`D1`) | **`BLOCKED`** | `reports/DATASET_PERMISSION_AUDIT.md` (`GPL 3.0+` UPCT/NLM; API `null` retained; visual check & download pending) |
| REFUGE1 registration, terms & download (`400`/`400`/`400`, `D1`/`D2`) | **`BLOCKED`** | `reports/DATASET_PERMISSION_AUDIT.md` (FAQ verified; truthful non-anonymous registration & download pending) |
| Actual archive checksums (SHA-256 / MD5 on real files) | **`NOT RUN`** | `D:\GlaucoTrust\data\raw\` is empty |
| 244 patients / 488 eyes / `333-87-68` reconciliation on real PAPILA | **`NOT RUN`** | `D:\GlaucoTrust\data\raw\papila\` missing |
| `D6` EfficientNet-B0 one-epoch FP32 benchmark & `60 GPU-h` rule applied | **`NOT RUN`** | Requires real dataset & Tesla T4; **zero synthetic timings invented** |
| Kaggle UI weekly GPU quota check (`30 h` docs vs `6 h` API, `D3`) | **`BLOCKED`** | Latest API `21600s` (`5.624 h` left, `2026-12-21`); UI check pending |
| **G0 gate readiness** | **`BLOCKED`** | **NOT ready for G0 until all `BLOCKED` / `NOT RUN` items above finish** |

---

## Approved `D6` Compute Benchmark Procedure (Prepared — `NOT RUN`)

*(No model code written; no synthetic benchmark executed; no timings invented; 135 runs NOT reduced.)*

Once real PAPILA v2 images are available and human approves running the benchmark on Kaggle:
1. Launch a fresh Kaggle **Tesla T4** session (`Internet ON`), run `env/kaggle/setup_py312_env.sh`, verify via `env/kaggle/run_py312.sh env/kaggle/verify_py312_env.py` (`Python 3.12.15`, `torch 2.11.0+cu130`).
2. Benchmark **ONLY** `timm` `efficientnet_b0` classifier (3-class head, ImageNet weights):
   - Input crop: **`384 × 384`**, batch size: **`16`**, training set size: `~390` real PAPILA images (4/5 outer-train fold).
   - **Device:** `1 × Tesla T4` (`cuda:0`).
   - **Primary precision:** **`FP32`** (governs the 60 GPU-hour compute decision).
   - **Optional comparison only:** `AMP (FP16)` reported separately; **never** used for training unless separately approved (`D10`).
3. Measure wall-clock epoch time (with `torch.cuda.synchronize()`, data loading & augmentations included) and peak VRAM (`torch.cuda.max_memory_allocated()`):
   - `t_head`: 1 head-only epoch (backbone frozen, lr `1e-3`).
   - `t_full`: 1 fully unfrozen epoch (all layers, lr `1e-4`).
4. Compute **conservative worst-case projection** (no early stopping):
   `projected_gpu_hours = 135 × (5 × t_head + 40 × t_full) / 3600`
5. Apply Master Plan §6 / `D3` rule strictly using measured **FP32** `projected_gpu_hours`:
   - `<= 60.0` GPU h → retain **135 runs** (split seeds `11, 22, 33`).
   - `> 60.0` GPU h → reduce to **90 runs** (split seeds `11, 22`).
6. Record raw logs, hardware, `nvidia-smi`, exact PyTorch/CUDA/timm versions, commit hash, and run ID into `reports/WP0.md` update.

---

## Prior-Art Integration Summary (Wundram et al., MIDL 2024)

Full 16-page PDF + public code review already completed in `reports/PRIOR_ART_REVIEW.md` (`PMLR 250:1725–1740`; `annawundram/glaucoma-diagnosis-pipeline` has no `LICENSE` file — no code copied). **No novelty is claimed.**

- **Similarities:** Two-stage ROI crop → OD/OC segmentation → clinical anatomy feature → `LogisticRegression`; treats segmentation variability as informative; compares against a visual CNN baseline and expert disagreement; rejects clinical diagnostic claims.
- **Differences:**
  1. **Task:** Binary (`suspect` vs `not suspect`, Chákṣu majority vote) vs GlaucoTrust **3-class** (`Healthy` / `Glaucoma` / `Suspect`, PAPILA clinical diagnosis).
  2. **Domain separation:** Wundram et al. trained the segmenter on Chákṣu (same dataset evaluated for classification) vs GlaucoTrust's strict external-only training (`REFUGE1` only; **PAPILA never trains/tunes localiser or segmenter**).
  3. **Uncertainty & anatomy:** Model-level probabilistic segmentation (`PHiSeg`, Prob. U-Net, MC Dropout, seed/expert ensembles) → `720→72`-bin **RTC** → MC marginalization vs GlaucoTrust deterministic U-Net + **$K=16$ TTA** → **vCDR** summary stats (`mean, std, q05, q95, valid_rate`).
  4. **Fusion & controls:** Pure anatomy classifier (standalone ResNet50) with no calibration/referral/bootstrap/C1 vs GlaucoTrust multimodal late fusion with `efficientnet_b0` logits, **C1** 20-perm patient-level shuffled-uncertainty control, **R1** referral, **R2** corruptions, calibration, Grad-CAM, and 2,000-resample patient-level bootstrap.
- **Key empirical caution (Table 1):** Probabilistic uncertainty improved **RTC** AUROC (`0.857 → 0.899`) **but NOT CDR alone** (`0.888` det. U-Net vs `0.869–0.890` probabilistic). Neutral/negative `M2 - M1` outcome is scientifically plausible and acceptable per G4.

---

## Run IDs and config hashes
- `none` (no training or benchmark run executed; no real dataset present).

## Deviations
1. **Schedule slippage (`D15`):** Execution date is `2026-12-21`, past Master Plan WP0 dates (`7–13 Dec 2026`). Master Plan dates left untouched; re-baseline pending `D3`.
2. **Local test interpreter:** Unit tests & `ruff` ran locally on **Python `3.14.5`** (verified Kaggle GPU environment is **Python `3.12.15`**). `scripts/audit.py` uses Python 3.12-compatible stdlib + Pillow only.
3. **`D8` alignment:** `pHash` duplicate detection is intentionally omitted from `scripts/audit.py` and deferred to WP2 per Master Plan §9 (differs from Playbook WP0 Task 4).
4. **Report status labels (`D15`):** Uses `PASS / FAIL / BLOCKED / NOT RUN`.

## Not done / problems
- Real **PAPILA v2** archive not downloaded (`data/raw/papila/` missing) and human licence verification pending.
- Real **REFUGE1** archives not downloaded (`data/raw/refuge1/` missing) and truthful non-anonymous registration pending.
- Real archive SHA-256/MD5 checksums not yet computed.
- 244-patient / 488-eye / `333-87-68` reconciliation not yet executed on real PAPILA files.
- `D6` EfficientNet-B0 FP32 Tesla T4 benchmark not yet executed.
- Kaggle UI weekly quota discrepancy (`30 h` official docs vs `6 h` / `21600s` API) unresolved.
- **Note:** `tests/unit/test_audit.py` uses temporary synthetic fixtures only; zero synthetic results placed in `reports/`.

## Questions for the human
1. Please complete Steps 1–3 in `reports/HUMAN_ACTION_PACKET.md` (PAPILA v2 licence confirmation & download; REFUGE1 registration & download; Kaggle UI quota & Active Events check).
2. Once real files are in `D:\GlaucoTrust\data\raw\`, authorize executing the data-dependent completion of WP0 (`scripts/audit.py` on real files + `D6` Tesla T4 benchmark on Kaggle Python 3.12.15) to close out G0.
