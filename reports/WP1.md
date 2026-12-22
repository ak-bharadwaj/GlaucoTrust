# GlaucoTrust — WP1 Report (Repo Scaffold, Lock File, CI, D14 Contracts, Stub Pipeline & API)

WP / commit: WP1 (Part A hardening — all 5 fixes verified with regression tests failing on `a46bb38`) / prior HEAD `a46bb38` (CI run `50970081960`: `success`)

> **Scope note:** **WP1 ONLY.** No model or training code was written, no datasets/patient images/checkpoints were added to Git or CI, and **zero stub results were placed in `reports/`**. Condition from `D17`: **`REFUGE1` (`D1`/`D2`) must be resolved before any WP3 work.** `D11` remains **`PROPOSED`**. WP2 has NOT started.

---

## Files changed
- Root & CI:
  - `pyproject.toml` (Python `>=3.12,<3.13`, `src/` layout, core API/contract deps + `[dev]` + `[ml]` extras, `pytest` & `ruff` config)
  - `requirements-lock.txt` (exact pinned Python `3.12.15` CPU/CI runtime + dev lock file; Kaggle CUDA 13.0 lock remains at `env/kaggle/evidence/requirements-kaggle-py312.lock`)
  - `.github/workflows/ci.yml` (Python `3.12`, Git hygiene guard blocking datasets/images/checkpoints/DBs, lock-file install, `ruff`, `pytest -q`)
  - `README.md` (project overview, disclaimer, repo layout, quick start)
  - `app.py` (localhost-only `127.0.0.1` Flask entrypoint, `debug=False`)
  - `configs/policy.stub.yaml` (stub `policy.yaml` matching approved `D14` schema verbatim, `class_order: ["healthy", "glaucoma", "suspect"]`, `review_bounds_source: "run_train_fundus_mask_p01_p99"`)
- Package (`src/glaucotrust/`):
  - `__init__.py`
  - `contracts/__init__.py`, `contracts/schemas.py` (approved `D14` Pydantic v2 schemas, state-matrix cross-field invariants, `ManifestRow` 19-column enums rejecting `g1020`/`refuge2`, `verify_bundle_manifest` SHA-256 + `class_order` check), `contracts/protocols.py` (all 8 Master Plan §7 module contract Protocols + `InferenceService`)
  - `preprocessing/__init__.py`, `preprocessing/validation.py` (shared upload validation: 10 MB limit, magic-byte JPEG/PNG sniffing, pre-decode `512 px` / `25 MP` cap, EXIF-stripping re-encode)
  - `services/__init__.py`, `services/audit_store.py` (SQLite `predictions` table with exact 12 Master Plan §7 line 187 columns + 24h `cleanup_expired_artifacts`), `services/stubs.py` (deterministic stub pipeline & PNG artifact store for wiring/tests ONLY)
  - `api/__init__.py`, `api/app.py` (Flask app factory with `GET /`, `POST /api/v1/predict`, `GET /api/v1/results/{id}/artifacts/{name}`, `GET /api/v1/health`, `GET /api/v1/model-info`, complete §7 error table, single-flight lock, CSRF check for browser sessions, `app.json.sort_keys = False`, `nosniff`, `no-store`, zero filename/image logging)
  - Empty WP-owned subpackage scaffolds: `data/`, `quality/`, `models/`, `anatomy/`, `uncertainty/`, `fusion/`, `evaluation/`, `explain/` (docstrings only — zero model/training code)
- Tests (`tests/`):
  - `tests/fixtures/__init__.py`, `tests/fixtures/synthetic.py` (pure synthetic PNG/JPEG builders only — zero patient images)
  - `tests/unit/test_contracts.py` (6 tests: `policy.stub.yaml`, `class_order` rejection, `PredictResponse` state matrix, `ManifestRow` enums/exclusions, `verify_bundle_manifest` tamper detection, upload sniffing/EXIF/dimensions/corrupt)
  - `tests/integration/test_stub_pipeline.py` (2 tests: end-to-end stub + exact 12-column SQLite `predictions` schema, 24h artifact cleanup)
  - `tests/api/test_api.py` (7 tests: `/`, `/health`, `/model-info`, `200` auto + artifacts + `404` disallow, `low_confidence`/`quality_review`/`anatomy_unavailable`, localisation failure + near-black/near-white `rejected_quality`, full error table `400`/`413`/`415`/`422`/`503`/`500` with no traceback, bad bundle checksum `503`/strict raise, CSRF enforcement)
- Part A WP1 hardening (`2026-12-22`, each fix backed by a test proven to fail on `a46bb38`):
  1. `src/glaucotrust/api/app.py` — **CSRF**: rejects cross-origin `POST /api/v1/predict` (`Origin` mismatch/`null`, `Referer` mismatch, `Sec-Fetch-Site: cross-site`) even with NO session cookie, and requires a valid CSRF token on all browser form posts (`403 CSRF_FAILED`, added to `ErrorDetail.code` in `schemas.py`; handles `RequestEntityTooLarge` safely).
  2. `src/glaucotrust/api/app.py` & `src/glaucotrust/services/stubs.py` — **Health/bundle check**: stub mode generates a complete §7 stub bundle OUTSIDE Git (`work_dir/stub_bundle`) via `generate_stub_bundle()` and verifies it through `verify_bundle_manifest()`; health never reports `bundle_loaded` or `checksums_verified` unless verification ran and passed.
  3. `src/glaucotrust/contracts/schemas.py` — **Required §7 bundle files**: `REQUIRED_BUNDLE_FILES` (`localizer.safetensors`, `segmenter.safetensors`, `classifier.safetensors`, `fusion.json`, `calibration.json`, `policy.yaml`) must all be present and listed in `manifest.json` `checksums`.
  4. `src/glaucotrust/api/app.py` — **24-hour artifact cleanup**: calls `cleanup_expired_artifacts(artifact_root, max_age_hours=24.0)` at app startup and on each `POST /api/v1/predict` inside the single-flight lock.
  5. `src/glaucotrust/services/stubs.py` & `src/glaucotrust/api/app.py` — **`B1` stub path**: passes `bundle_model_path` into `StubInferenceService`/`StubDecisionService`; with `bundle_model_path == "B1"` the stub returns `path = "visual_only"` (with `M2`, `"fusion"` or `"visual_only_fallback"`).
  - Updated `tests/unit/test_contracts.py` (+1 regression test) and `tests/api/test_api.py` (+4 regression tests; upgraded `test_bad_bundle_checksum_fails_health_and_strict_startup` to include all 6 §7 files and test tampered `policy.yaml` specifically; updated `test_csrf_enforced_when_browser_session_exists` to expect `403 CSRF_FAILED`).
- Lint & pytest remediation (`2026-12-22`):
  - `pyproject.toml` (added `pythonpath = ["."]` under `[tool.pytest.ini_options]` so plain `pytest -q` imports `tests`)
  - `tools/verify_raw_datasets.py` (fixed `UP017`: `datetime.UTC`)
  - `.github/workflows/ci.yml` (expanded `ruff` step to `ruff check src scripts tests tools app.py`)
  - `reports/WP1.md` (recorded rejected `be47849` CI run `50969555472` as history; noted `ruff check .` still flags 8 items solely inside preserved `env/kaggle/` evidence)
- *(Untouched: `docs/GlaucoTrust Master Plan.md`, `GlaucoTrust_Antigravity_Execution_Playbook.md`, `docs/DECISIONS.md`, `env/kaggle/`, `data/raw/papila/`.)*

---

## Commands run and raw unedited output (tail)

### `2026-12-22` — Part A Hardening & Proof That All 5 New Tests Fail on `a46bb38`
```text
> D:\GlaucoTrust\.venv\Scripts\ruff.exe check src scripts tests tools app.py
All checks passed!
RUFF_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\pytest.exe -q -o addopts=""
.........................................                                [100%]
41 passed in 1.90s
PYTEST_EXIT=0

> [git worktree at a46bb38 running ONLY the 5 new regression tests]
FFFFF                                                                    [100%]
FAILED tests/unit/test_contracts.py::test_verify_bundle_manifest_requires_all_section7_files
FAILED tests/api/test_api.py::test_csrf_rejects_cross_origin_and_browser_posts_without_session
FAILED tests/api/test_api.py::test_health_requires_verify_bundle_manifest_to_run_and_pass
FAILED tests/api/test_api.py::test_app_runs_24h_artifact_cleanup
FAILED tests/api/test_api.py::test_b1_bundle_uses_visual_only_stub_path
5 failed, 13 deselected in 0.70s
OLD_A46BB38_EXIT=1
```

### `2026-12-22` — `a46bb38` Real `git clone` & CI Run `50970081960`
```text
Run CI (50970081960) completed with 'success'
url: https://github.com/ak-bharadwaj/GlaucoTrust/actions/runs/50970081960
CLONE_RUFF_EXIT=0 (All checks passed!)
CLONE_PYTEST_EXIT=0 (36 passed in 1.67s)
```

### `2026-12-22` — Local Check After Remediation (`pythonpath = ["."]` & `tools/` `UP017`)
```text
> D:\GlaucoTrust\.venv\Scripts\ruff.exe check src scripts tests tools app.py
All checks passed!
RUFF_CLEAN_EXIT=0

> D:\GlaucoTrust\.venv\Scripts\ruff.exe check .
(8 errors solely inside preserved env/kaggle/:
  - env/kaggle/glaucotrust_kaggle_env_setup.ipynb: 7 items [E401 x2, I001 x3, UP017 x1, SIM105 x1]
  - env/kaggle/verify_py312_env.py:70: 1 item [UP017])
RUFF_DOT_EXIT=1

> D:\GlaucoTrust\.venv\Scripts\pytest.exe -q
....................................                                     [100%]
PLAIN_PYTEST_EXIT=0
```

### Earlier Failed CI Run — Preserved as History (`be47849`, Run `50969555472`)
```text
completed	failure	feat(wp1): scaffold repo, lock file, CI, D14 contracts, stub pipeline…	CI	main	push	50969555472	46s	2026-12-22T04:10:06Z
ERROR collecting tests/api/test_api.py
  tests/api/test_api.py:13: in <module>
    from tests.fixtures.synthetic import make_jpeg_with_exif_bytes, make_png_bytes
  E   ModuleNotFoundError: No module named 'tests'
ERROR collecting tests/integration/test_stub_pipeline.py
  tests/integration/test_stub_pipeline.py:16: in <module>
    from tests.fixtures.synthetic import make_png_bytes
  E   ModuleNotFoundError: No module named 'tests'
ERROR collecting tests/unit/test_contracts.py
  tests/unit/test_contracts.py:35: in <module>
    from tests.fixtures.synthetic import make_jpeg_with_exif_bytes, make_png_bytes
  E   ModuleNotFoundError: No module named 'tests'
Interrupted: 3 errors during collection
##[error]Process completed with exit code 2.
```
*(Root cause: prior local verification used `python -m pytest` which puts `.` on `sys.path`; plain `pytest -q` lacked `pythonpath = ["."]` in `pyproject.toml`.)*

### Earlier Local Fresh-Copy Run (`be47849`, `python -m pytest` — History Only)
```text
> uv venv --python 3.12.15 <scratch>/venv
> uv pip install --python <scratch>/venv/Scripts/python.exe -r <scratch>/repo/requirements-lock.txt
Resolved 22 packages in 26ms
Installed 22 packages in 826ms
> uv pip install --python <scratch>/venv/Scripts/python.exe --no-deps -e <scratch>/repo
 + glaucotrust==0.1.0 (from file:///C:/Users/dorni/.gemini/antigravity/brain/f7e771d6-ac24-4ae8-a639-ea57718489c1/scratch/wp1_fresh_test/repo)

=== FRESH VENV PYTHON ===
C:\Users\dorni\.gemini\antigravity\brain\f7e771d6-ac24-4ae8-a639-ea57718489c1\scratch\wp1_fresh_test\venv\Scripts\python.exe
3.12.15
C:\Users\dorni\.gemini\antigravity\brain\f7e771d6-ac24-4ae8-a639-ea57718489c1\scratch\wp1_fresh_test\repo\src\glaucotrust\__init__.py
=== FRESH VENV RUFF ===
All checks passed!
FRESH_RUFF_EXIT=0
=== FRESH VENV PYTEST ===
============================= test session starts =============================
platform win32 -- Python 3.12.15, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\Users\dorni\.gemini\antigravity\brain\f7e771d6-ac24-4ae8-a639-ea57718489c1\scratch\wp1_fresh_test\repo
configfile: pyproject.toml
testpaths: tests
collected 36 items

tests\api\test_api.py .......                                            [ 19%]
tests\integration\test_stub_pipeline.py ..                               [ 25%]
tests\unit\test_audit.py ................                                [ 69%]
tests\unit\test_benchmark_d6.py .....                                    [ 83%]
tests\unit\test_contracts.py ......                                      [100%]

============================= 36 passed in 4.03s ==============================
FRESH_PYTEST_EXIT=0
```

*(Earlier first test run caught 2 genuine bugs in `src/glaucotrust/api/app.py`, both fixed before the fresh-copy verification above: (1) Flask's default `json.sort_keys=True` sorted `probabilities` alphabetically instead of canonical `class_order` `["healthy", "glaucoma", "suspect"]` → set `app.json.sort_keys = False`; (2) `RequestEntityTooLarge` raised lazily inside `request.files.get("image")` was swallowed by `except Exception:` returning `500` instead of `413` → re-raised `RequestEntityTooLarge` to Flask's `413` JSON handler. Also resolved `I001` import sorting in `tests/integration/test_stub_pipeline.py` and `SIM108` ternary in `scripts/audit.py:163`.)*

---

## Each pass criterion: PASS / FAIL with evidence file

*(Using `PASS / FAIL / BLOCKED / NOT RUN` per `D15`.)*

| Criterion | Status | Evidence File / Reason |
|---|---|---|
| Repo structure matching Master Plan §8 (`src/glaucotrust/*`, `tests/*`, `configs/`, `app.py`, `README.md`) | **`PASS`** | Verified in fresh-copy tree above |
| `pyproject.toml` & exact `requirements-lock.txt` (Python `3.12.15`) | **`PASS`** | `pyproject.toml`, `requirements-lock.txt` (`21` cross-platform pins; Kaggle CUDA 13.0 lock at `env/kaggle/evidence/requirements-kaggle-py312.lock`) |
| Fresh `git clone` install & plain `pytest -q` (`a46bb38`) | **`PASS`** | Real `git clone` + new Python `3.12.15` venv: `36 passed in 1.67s` (`CLONE_PYTEST_EXIT=0`) |
| CI workflow (`.github/workflows/ci.yml`) remote GitHub Actions (`a46bb38`) | **`PASS`** *(Part A push CI pending)* | Run `50970081960`: `success` (prior `be47849` run `50969555472` **`FAIL`** preserved above) |
| Part A hardening (5 fixes + 5 regression tests failing on `a46bb38`) | **`PASS`** | `41 passed in 1.90s`; `5 failed, 13 deselected in 0.70s` against `a46bb38` worktree |
| `ruff check src scripts tests tools app.py` clean | **`PASS`** | `All checks passed!` (`RUFF_CLEAN_EXIT=0`) |
| `ruff check .` (entire repo) | **`FAIL`** *(expected — evidence preserved)* | Flags 8 items solely in `env/kaggle/` (`glaucotrust_kaggle_env_setup.ipynb`, `verify_py312_env.py`), intentionally left untouched as historical evidence |
| Local plain `pytest -q` (existing `.venv`) | **`PASS`** | `.................................... [100%]` (`PLAIN_PYTEST_EXIT=0`) |
| No training/model code, no stub results in `reports/`, no data/checkpoints in Git | **`PASS`** | `models/` docstring-only; `reports/` has zero stub predictions; `.gitignore` covers `/data/raw/` |
| `REFUGE1` (`D1`/`D2`) prerequisite (G0 condition, due **before WP3**) | **`BLOCKED`** | Pending human registration & download before WP3 |
| `D11` missing/empty/corrupt annotation rules (due **before WP3**) | **`NOT RUN`** | Remains **`PROPOSED`** in `reports/WP1_DECISION_PROPOSALS.md` |

---

## Run IDs and config hashes
- `none` (WP1 scaffold & stub wiring only — no model training, no evaluation, no benchmark run).

## Deviations
1. **Schedule slippage (`D15`):** Execution date is `2026-12-22`, past Master Plan WP1 dates (`14–20 Dec 2026`). Master Plan dates untouched.
2. **Core vs `[ml]` dependency split:** `pyproject.toml` puts the lightweight API/contracts/preprocessing stack in core dependencies (locked in `requirements-lock.txt`) and heavy GPU ML packages (`torch`, `timm`, `segmentation-models-pytorch`, `opencv-python-headless`, `grad-cam`, etc.) in `[ml]` extra (full CUDA 13.0 exact lock stays in `env/kaggle/evidence/requirements-kaggle-py312.lock`) so CI installs cleanly in seconds without multi-GB CUDA wheels.
3. **CI `ruff` scope:** Checks `src scripts tests tools app.py`. Running `ruff check .` still flags **8** items solely inside `env/kaggle/` (`glaucotrust_kaggle_env_setup.ipynb` and `verify_py312_env.py`), which are intentionally left untouched as historical evidence.
4. **Fresh-clone verification:** Earlier `be47849` local check mistakenly ran `python -m pytest` instead of plain `pytest -q` and failed in CI (`50969555472`). Remediation commit adds `pythonpath = ["."]`; true fresh `git clone` + plain `pytest -q` and remote CI verification run immediately after push.

## Not done / problems
- No `WP2` manifest/split code started (`data/manifests/`, `data/splits/` still empty).
- **`REFUGE1` (`D1`/`D2`)** still pending — **must be resolved before any WP3 work** (`D17`).
- **`D11`** final missing/empty/corrupt annotation rules remain **`PROPOSED`** — must be approved before WP3.
- Stub endpoints are for API/contract verification only and return synthetic stub outputs (`is_stub: true`, `bundle_version: "0.0.0-stub"`).

## Questions for the human
1. Confirm WP1 review and whether you authorize starting **WP2** only (`manifest, both experts' masks, pHash duplicates, patient-grouped folds`).
2. Reminder: resolve **`REFUGE1` (`D1`/`D2`)** and approve **`D11`** before any **WP3** work.
