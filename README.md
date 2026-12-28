# GlaucoTrust

> **Disclaimer:** Research prototype only; **not** a clinical diagnostic device.

Authoritative plan: [`docs/GlaucoTrust Master Plan.md`](docs/GlaucoTrust%20Master%20Plan.md)  
Decision register: [`docs/DECISIONS.md`](docs/DECISIONS.md)  
Post-hoc extension: [`docs/EXTENSION.md`](docs/EXTENSION.md) · [`reports/EXTENSION_REPORT.md`](reports/EXTENSION_REPORT.md)  
`v2, post-hoc` recipe list: [`docs/V2_RECIPE.md`](docs/V2_RECIPE.md)  
Manuscript draft (IEEE format): [`paper/draft.md`](paper/draft.md) · PDF: [`paper/main.pdf`](paper/main.pdf)  
Sequenced Kaggle rerun guide (all 16 runners): [`env/kaggle/runners/README.md`](env/kaggle/runners/README.md)

## One-Command Local Offline Setup & Start (Windows PowerShell)

1. **Setup** (creates Python 3.12 `.venv`, installs CPU ML stack, verifies & assembles offline bundle from gitignored `models_local/` if present):
```powershell
.\setup.ps1
```

2. **Start** (runs fully offline on CPU at `http://127.0.0.1:5000`, `debug=False`, `HF_HUB_OFFLINE=1`):
```powershell
.\start.ps1
```

### Private Model Weights (`models_local/`, gitignored)
Place the three checksum-verified `.safetensors` files downloaded from your private Kaggle account in `models_local/`:
- `localizer.safetensors` (SHA-256 `36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801`)
- `segmenter.safetensors` (SHA-256 `F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020`)
- `classifier_b1_demo.safetensors` (`A6281FAE962D7C1DB8A4F8E986A7B3A36E16032996B54A1AFA6D133F716D1080`, balanced class weights `[0.486948, 1.879845, 2.412935]`, supersedes unweighted WP9 refit) or `classifier.safetensors`

## Summary of Main Study Status
- **WP0–WP2:** Complete (`PAPILA v2` `244` patients / `488` eyes; `Chákṣu v2` `1,345` images `CC BY 4.0`).
- **WP3 / G1:** v1 `FAIL` (`0.91701`), single `D21` retry **`PASS / APPROVED`** (`0.99385`).
- **WP4 / G2:** `135/135` runs, `B1` macro-F1 **`0.502236`** vs majority `0.270402` → **`PASS / APPROVED`**.
- **WP5 / G3:** Zero-shot Chákṣu → PAPILA cup Dice `0.50728`, vCDR MAE `0.19105` → **`FAIL`** (accepted no retry per `D4`/`D23`).
- **WP6–WP7 / G4:** Negative/neutral (`M2−M1 = -0.003163`, CI `[-0.0149, +0.0075]`); shipped bundle uses **`B1`** (`T = 3.32148`).
- **WP8–WP9:** Calibration (`ECE-10 0.1919 → 0.0550`), `R2` corruptions, Grad-CAM (`conv_head`), offline UI & security complete.

## Testing (CI / Fresh Clone)
```bash
ruff check src scripts tests
pytest -q
```
