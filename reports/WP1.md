# GlaucoTrust — WP1 Report (Repo Scaffold, Lock File, CI, D14 Contracts, Stub Pipeline & API)

WP / commit: WP1 (complete — fresh-copy Python 3.12.15 install, ruff clean, 36/36 pytest passing) / prior HEAD 664eb1c (G0 conditional approval + D9/D14)

> **Scope note:** **WP1 ONLY.** No model or training code was written, no datasets/patient images/checkpoints were added to Git or CI, and **zero stub results were placed in `reports/`**. Condition from `D17`: **`REFUGE1` (`D1`/`D2`) must be resolved before any WP3 work.** `D11` remains **`PROPOSED`**.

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
- Lint cleanup (no logic change):
  - `scripts/audit.py` line 163 (`SIM108` ternary for `ruff` clean across `src scripts tests app.py`)
- Report:
  - `reports/WP1.md` (this report)

*(Untouched: `docs/GlaucoTrust Master Plan.md`, `GlaucoTrust_Antigravity_Execution_Playbook.md`, `docs/DECISIONS.md`, `tools/`, `env/kaggle/evidence/`, `data/raw/papila/`.)*

---

## Commands run and raw unedited output (tail)

### Fresh-copy isolated Python `3.12.15` install, `ruff`, and `pytest` (`2026-12-22`)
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
| Fresh-copy install from `requirements-lock.txt` + `--no-deps -e .` | **`PASS`** | Raw output above (`22` packages + `glaucotrust==0.1.0` on Python `3.12.15`) |
| CI workflow (`.github/workflows/ci.yml`) with Git hygiene guard, `ruff`, and `pytest -q` | **`PASS`** *(file added)* / **`NOT RUN`** *(remote GitHub Actions)* | `.github/workflows/ci.yml` (will execute automatically on push to `main`) |
| Approved `D14` contracts & all 8 §7 module Protocols | **`PASS`** | `src/glaucotrust/contracts/`, `tests/unit/test_contracts.py` (`6` passed) |
| Stub pipeline & exact 12-column SQLite `predictions` table + 24h cleanup | **`PASS`** | `src/glaucotrust/services/`, `tests/integration/test_stub_pipeline.py` (`2` passed) |
| Flask API endpoints & full §7 error table (`400`/`413`/`415`/`422`/`503`/`500`, CSRF, artifacts, health, model-info) | **`PASS`** | `src/glaucotrust/api/app.py`, `tests/api/test_api.py` (`7` passed) |
| `ruff check src scripts tests app.py` clean | **`PASS`** | `All checks passed!` (`FRESH_RUFF_EXIT=0`) |
| `pytest -q` passes (all unit + integration + API tests) | **`PASS`** | `36 passed in 4.03s` (`FRESH_PYTEST_EXIT=0`) |
| No training/model code, no stub results in `reports/`, no data/checkpoints in Git | **`PASS`** | `models/` docstring-only; `reports/` has zero stub predictions; `.gitignore` covers `/data/raw/` |
| `REFUGE1` (`D1`/`D2`) prerequisite (G0 condition, due **before WP3**) | **`BLOCKED`** | Pending human registration & download before WP3 |
| `D11` missing/empty/corrupt annotation rules (due **before WP3**) | **`NOT RUN`** | Remains **`PROPOSED`** in `reports/WP1_DECISION_PROPOSALS.md` |

---

## Run IDs and config hashes
- `none` (WP1 scaffold & stub wiring only — no model training, no evaluation, no benchmark run).

## Deviations
1. **Schedule slippage (`D15`):** Execution date is `2026-12-22`, past Master Plan WP1 dates (`14–20 Dec 2026`). Master Plan dates untouched.
2. **Core vs `[ml]` dependency split:** `pyproject.toml` puts the lightweight API/contracts/preprocessing stack in core dependencies (locked in `requirements-lock.txt`) and heavy GPU ML packages (`torch`, `timm`, `segmentation-models-pytorch`, `opencv-python-headless`, `grad-cam`, etc.) in `[ml]` extra (full CUDA 13.0 exact lock stays in `env/kaggle/evidence/requirements-kaggle-py312.lock`) so CI installs cleanly in seconds without multi-GB CUDA wheels.
3. **CI `ruff` scope:** Checks `src scripts tests app.py` (leaving pre-existing `tools/verify_raw_datasets.py:345` `UP017` untouched to preserve commit `1e8b280`).
4. **Fresh-copy verification note:** Verified locally via isolated copy of repo (excluding `.git`/`.venv`/`data/raw`) + brand-new Python `3.12.15` venv; GitHub Actions CI will verify a true fresh `git clone` on Ubuntu upon push.

## Not done / problems
- No `WP2` manifest/split code started (`data/manifests/`, `data/splits/` still empty).
- **`REFUGE1` (`D1`/`D2`)** still pending — **must be resolved before any WP3 work** (`D17`).
- **`D11`** final missing/empty/corrupt annotation rules remain **`PROPOSED`** — must be approved before WP3.
- Stub endpoints are for API/contract verification only and return synthetic stub outputs (`is_stub: true`, `bundle_version: "0.0.0-stub"`).

## Questions for the human
1. Confirm WP1 review and whether you authorize starting **WP2** only (`manifest, both experts' masks, pHash duplicates, patient-grouped folds`).
2. Reminder: resolve **`REFUGE1` (`D1`/`D2`)** and approve **`D11`** before any **WP3** work.
