# WP9 Report — Bundle, Real Inference Pipeline, UI, Security & Demo Instructions

**Date:** `2026-12-26`  
**Status:** **`COMPLETE`** (`B1` visual-only bundle shipped per `D23` / `G4` rule)  
**Evidence files:** `reports/wp9/demo_refit_meta.json`, `scripts/build_bundle.py`, `src/glaucotrust/services/real_pipeline.py`, `app.py`

## 1. Private Model Weights Inventory (`isPrivate = True`, ZERO Weights in Git)

| Artifact | Private Kaggle Kernel Output | SHA-256 |
|---|---|---|
| `localizer.safetensors` (`G1` approved `D21`) | `bharadwajakshith/glaucotrust-wp3-localizer-g1-d21` → `wp3_d21_out/localizer_d21.safetensors` | `36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801` |
| `segmenter.safetensors` (`WP5`, `G3 = FAIL`) | `bharadwajakshith/glaucotrust-wp5-segmenter-s0` → `wp5_out/segmenter.safetensors` | `F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020` |
| `classifier.safetensors` (`WP9` all-PAPILA `B1` demo refit, **balanced rerun**) | `bharadwajakshith/glaucotrust-wp9-b1-demo-balanced` → `b1_demo_balanced/classifier.safetensors` | `A6281FAE962D7C1DB8A4F8E986A7B3A36E16032996B54A1AFA6D133F716D1080` |
| `classifier.safetensors` *(superseded unweighted refit, history)* | `bharadwajakshith/glaucotrust-wp8-r2-wp9-demo` → `wp8_wp9_out/classifier.safetensors` | `6D340156DA75EABE5DD612FA28134B0F0A7C1FA90E3986B59E960BBF3CC269CA` |

- **All-PAPILA `B1` demo refit provenance (`demo_refit_meta.json`):** `n_train_eyes = 485` (`3` unlocalized skipped), `head_epochs = 5` (`lr = 1e-3`), `full_lr = 1e-4` (most frequent across `13/15` outer folds), `full_epochs = 13` (overall median best inner epoch), **`class_weights = [0.486948, 1.879845, 2.412935]`** on `[332, 86, 67]`. **Training-set scores are NEVER computed or reported (Master Plan §7).**
- **Disclosed historical bug (resolved `2026-12-27`):** In commit `356cf1d`, `scripts/run_r2_and_demo.py` passed a `dict` `{0: cnt[0], 1: cnt[1], 2: cnt[2]}` to `compute_balanced_class_weights(...)`, resulting in unweighted **`class_weights = [1.0, 1.0, 1.0]`** for the earlier checkpoint (`6D340156...`). **This did NOT affect `WP4` (`135/135` CV), `G2`, `WP6`, `WP7`, or `R2`.** The fixed script was rerun on Kaggle T4 (`bharadwajakshith/glaucotrust-wp9-b1-demo-balanced`, SHA-256 `A6281FAE...`), which now populates `bundle_local/` and `reports/wp9/demo_refit_meta.json`.

## 2. Security & §7 Contract Checklist
- Localhost only (`127.0.0.1:5000`), `DEBUG = False`, single-flight locking (`503 BUSY`).
- EXIF-stripping re-encode on upload, generated UUID filenames, 10 MB & 25 MP caps (`413`/`422`), content-sniffed JPEG/PNG (`415`).
- Cross-origin POST rejection even without session cookie + CSRF token validation (`403 CSRF_FAILED`).
- `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, strict artifact allowlist (`disc`, `cup`, `spread`, `gradcam`).
- SQLite 12-column `predictions` audit table + 24-hour artifact cleanup at startup and request time.
- Startup refuses mismatched SHA-256 checksums, missing §7 files, or wrong `class_order`.

## 3. Running the Local Demo

### Option A — Fresh-Clone Stub Demo (No Weights / GPU Needed)
```bash
git clone https://github.com/ak-bharadwaj/GlaucoTrust.git
cd GlaucoTrust
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
ruff check src scripts tests
python app.py               # Serves http://127.0.0.1:5000 (stub mode)
```

### Option B — Real `B1` Model Bundle Demo (Private Weights Required)
1. Install optional ML extras: `pip install -e ".[ml]"`
2. Download the three private `.safetensors` files listed in Section 1 from your Kaggle account into a local folder outside Git (e.g., `D:\glaucotrust_weights\`).
3. Assemble and checksum-verify the §7 bundle:
   ```bash
   python scripts/build_bundle.py \
     --out-dir D:\glaucotrust_bundle \
     --localizer D:\glaucotrust_weights\localizer_d21.safetensors \
     --segmenter D:\glaucotrust_weights\segmenter.safetensors \
     --classifier D:\glaucotrust_weights\classifier.safetensors \
     --calibration-json reports/wp7/calibration.json \
     --demo-meta-json reports/wp9/demo_refit_meta.json \
     --git-commit <HEAD_SHA> \
     --fold-hash 237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95 \
     --data-hash 15B053DFF496BC8E53EB8A8D0707EF73BA3D56C988EEA92B65832C9C82852A7D
   ```
4. Launch localhost server:
   ```bash
   export GLAUCOTRUST_BUNDLE_DIR=D:\glaucotrust_bundle
   export GLAUCOTRUST_DEVICE=cpu
   python app.py
   ```
5. Open `http://127.0.0.1:5000` (health check: `GET /api/v1/health`, info: `GET /api/v1/model-info`).
