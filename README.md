# GlaucoTrust

> **Disclaimer:** Research prototype only; **not** a clinical diagnostic device.

Authoritative plan: [`docs/GlaucoTrust Master Plan.md`](docs/GlaucoTrust%20Master%20Plan.md) (dated 03 December 2026).  
Decision register: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Current Status
- **WP0 / G0:** **`APPROVED` (conditional)** (`D17`) — `PAPILA v2` verified & reconciled (`244` patients / `488` eyes / `333-87-68`), `D6` FP32 Tesla T4 benchmark `33.47 h <= 60.0 h` → `KEEP_135_RUNS`. Condition: **`REFUGE1` (`D1`/`D2`) must be resolved before any WP3 work.**
- **WP1:** Repository scaffold, exact lock file, CI, approved `D9`/`D14` contracts, stub pipeline, and Flask API (`health`, `predict`, `model-info`, `artifacts`, `/`). **No model or training code yet.**

## Repository Layout
```text
app.py                      # Localhost-only Flask entrypoint (debug off)
pyproject.toml              # Package metadata & Python 3.12 requirement
requirements-lock.txt       # Exact WP1 CPU/CI runtime + dev lock file
configs/policy.stub.yaml    # Stub policy.yaml matching approved D14 schema
env/kaggle/evidence/requirements-kaggle-py312.lock  # Kaggle CUDA 13.0 GPU lock
src/glaucotrust/
  contracts/                # Pydantic v2 D14 schemas & §7 module Protocols
  preprocessing/            # Shared upload validation, magic-byte sniffing, EXIF stripping
  services/                 # SQLite audit store, artifact cleanup, WP1 stub pipeline
  api/                      # Flask app factory & §7 endpoints
  data/ quality/ models/ anatomy/ uncertainty/ fusion/ evaluation/ explain/
scripts/                    # WP0 audit & D6 benchmark scripts
tests/                      # unit/, integration/, api/, fixtures/ (synthetic only)
data/                       # Local raw/ (gitignored), manifests/, splits/
reports/                    # Committed WP reports (no stub/synthetic results)
```

## Quick Start (Python 3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
pip install --no-deps -e .
ruff check src scripts tests app.py
pytest -q
```

Run the stub Flask app locally (`127.0.0.1` only, `debug=False`):
```bash
python app.py
```

## Boundaries
- No datasets, patient images, or model checkpoints are tracked in Git or CI.
- Stub pipeline outputs exist solely for application wiring/testing and are **never** placed in `reports/`.
