# GlaucoTrust — WP3 Report (G1 **FAIL** — Stopped for Human Decision; No Retries Performed)

WP / commit: WP3 / code commit `d588c4cb97a4a6557660e41280fe76974b151a4f` (CI run `51332763470`: `success`) / **G1 NOT APPROVED (`FAIL`: `0.91701 < 0.95`)**

> **STOP CONDITION HIT (`G1` `FAIL`):** Zero-shot PAPILA v2 localisation achieved **`full_disc_in_crop_mean = 0.91701`** (`exp1: 0.91598` [`447/488`], `exp2: 0.91803` [`448/488`]), below the pre-specified Master Plan §9 target of **`>= 0.95`**. Per approved **`docs/DECISIONS.md` `D4`**, **NO PAPILA-informed tuning or retries were performed**, **G1 is NOT approved**, and **WP4 has NOT been started**.

---

## Files changed (WP3 total)
- Approved decision & contract commit (`ced11c1`, CI run `51327890471`: `success`):
  - `docs/DECISIONS.md` (`D20` approved, `D11 §A` & `D14` amended, `D1`/`D2`/`D17` updated)
  - `src/glaucotrust/contracts/schemas.py` (`DatasetId = Literal["papila", "chaksu"]`, `DatasetVersion = Literal["papila-v2", "chaksu-v2"]`)
  - `tests/unit/test_contracts.py`
- WP3 code & tests commit (`d588c4c`, CI run `51332763470`: `success`):
  - `src/glaucotrust/preprocessing/geometry.py` (shared letterbox, disc-bbox ONH crop, exact inverse, `>= 0.1%` area rule, ImageNet norm, G1 check, Dice/IoU/bbox IoU)
  - `src/glaucotrust/quality/gate.py` (pure NumPy/Pillow `FundusQualityService` & `fit_review_bounds`)
  - `src/glaucotrust/models/segmentation.py` (lazy `smp.Unet` EfficientNet-B0 `classes=1|2`, `D11` `0.5*soft_Dice + 0.5*BCE`, `safetensors` I/O, `UnetDiscLocalizer`)
  - `scripts/build_chaksu_manifest.py` (Option A pooled 85/15 camera-stratified split `seed=42`, known `Bosch` `P<n>` grouped, zero-PAPILA guard)
  - `scripts/train_localizer.py` (Chákṣu-only disc localiser trainer, `RGBA` anti-aliased `> 127` polarity-verified loader, zero-PAPILA guard, `max_train_hours=10.0` cap)
  - `scripts/eval_localiser.py` (strictly zero-shot PAPILA v2 G1 evaluator against canonical `exp1`/`exp2` disc masks, ignoring `" 2.txt"` per `D16`)
  - `tests/unit/test_wp3_geometry_and_quality.py` (4 WP3 unit tests; `61 passed` total)
- WP3 report & committed run metrics (this commit — NO datasets, NO patient images, NO `.safetensors` weights):
  - `reports/WP3.md`
  - `reports/wp3/chaksu_archive_provenance.json`
  - `reports/wp3/chaksu_bundle_summary.json`
  - `reports/wp3/chaksu_mask_audit_summary.json`
  - `reports/wp3/chaksu_split_summary.json`
  - `reports/wp3/localizer_train_metrics.json`
  - `reports/wp3/g1_eval_summary.json`
  - `reports/wp3/g1_eval_per_eye.csv`

---

## Run IDs and config hashes

| Artifact / Run | Identifier / Hash |
|---|---|
| **Chákṣu v2 CPU prep kernel** (`enable_gpu: false`, private) | `bharadwajakshith/glaucotrust-chaksu-v2-prep` **v1** (`COMPLETE`, `938s`, 0 GPU quota) |
| `Test.zip` (`2,704,908,552 B`) | MD5 `9fdac2596e1e884c7a19dabce1ee7339` (`match: true`), SHA-256 `90E89AD01BFB0C4C238BA22A4A46AB46B5849E2FC9253C7BDA09509F6CA259FA` |
| `Train.zip` (`8,629,271,653 B`) | MD5 `116970c47a89d435523f5c371b8d74a6` (`match: true`), SHA-256 `3C0FB482D6B711A8DB418F98797007163DB3E5BCB5ABCA3D8FFD0C462F9EDF37` |
| Packed private bundle `chaksu_v2_staple.tar` (`1,643,315,200 B`) | SHA-256 `B1B59E20412C64E68412D0AB96FC4398B03935E25FA4C0613D390209CC15E78C` |
| Option A Chákṣu split (`seed=42`, 85/15, camera-stratified, Bosch `P<n>` grouped) | `split_hash`: `9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127` |
| **WP3 T4 localiser + G1 kernel** (`NvidiaTeslaT4`, private) | `bharadwajakshith/glaucotrust-wp3-localizer-g1` **v1** (`COMPLETE`, `3,011s`, commit `d588c4cb97a4a6557660e41280fe76974b151a4f`) |
| Training config hash | `9EAA1350491647C2B6A768952EC9E6805754F15EC8FAB6FDD2E0BAC064DECD6D` |
| `localizer.safetensors` (stays private on Kaggle ONLY) | SHA-256 `6A096AB485DE8974B6B34BAB37E0FB71E0BB3850526D9A1D3C637BB3FE472277` |
| GPU quota (before → after WP3) | `1509.647s` → `4525.532s` used out of `108000s` (`+3015.885s` ≈ `0.838 h`; **`28.74 h` remaining**) |

*(Note: local `Test.zip.part` from cancelled `task-1077` remains gitignored under `data/raw/chaksu/`. Chákṣu was stored as a private Kaggle kernel output `bharadwajakshith/glaucotrust-chaksu-v2-prep` mounted via `kernel_sources` to keep zero patient/external data in Git or slow local transfer.)*

---

## Commands run and raw unedited output (tail)

### 1. Chákṣu v2 `STAPLE` Mask & Split Audit (`bharadwajakshith/glaucotrust-chaksu-v2-prep`)

```text
total_rows: 1345  (train/Bosch: 104, train/Forus: 95, train/Remidio: 810,
                   test/Bosch: 41,  test/Forus: 31,  test/Remidio: 264)
unpaired_count: 0   size_mismatch_count: 0
empty_disc_count: 0 empty_cup_count: 0
cup_outside_disc_gt_0_05_count: 0  (max cup_outside_disc_frac: 0.00187, count>0: 31)
cup_area > disc_area: 0
disc modes: {'RGBA': 1345}  cup modes: {'RGBA': 1345}  (all min=0 bg, max=255 fg; anti-aliased edge pixels 1..254 -> thresholded at >127)
disc_area_frac (>127): min=0.00865 p05=0.01261 median=0.01834 p95=0.02671 max=0.04866
cup_area_frac  (>127): min=0.00128 p05=0.00314 median=0.00573 p95=0.01080 max=0.02988
img sizes: Bosch {(1920, 1440): 145}, Forus {(2048, 1536): 126}, Remidio {(2448, 3264): 1073, (1969, 2166): 1}
Option A split: train=1143 (Bosch 123, Forus 107, Remidio 913), val=202 (Bosch 22, Forus 19, Remidio 161)
known_patient_id_rows: 60 (30 Bosch P<n> pairs grouped), missing_patient_id_rows_image_level: 1285
patient_overlap_count: 0   papila_paths_present: 0
```

### 2. Chákṣu-Only Disc Localiser Training (`reports/wp3/localizer_train_metrics.json`)

```json
{
  "device": "cuda",
  "gpu_name": "Tesla T4",
  "torch_version": "2.11.0+cu130",
  "cuda_version": "13.0",
  "best_epoch": 18,
  "epochs_run": 33,
  "best_val_dice_mean": 0.97686,
  "best_val_dice_by_camera": {
    "Bosch": 0.97776,
    "Forus": 0.97631,
    "Remidio": 0.9768
  },
  "total_train_seconds": 2164.8,
  "total_train_hours": 0.6013,
  "checkpoint_sha256": "6A096AB485DE8974B6B34BAB37E0FB71E0BB3850526D9A1D3C637BB3FE472277"
}
```

### 3. Zero-Shot PAPILA v2 G1 Evaluation (`reports/wp3/g1_eval_summary.json` — verbatim key metrics)

```json
{
  "evaluation": "zero_shot_papila_v2_g1_localisation",
  "crop_scale": 3.0,
  "min_disc_area_fraction": 0.001,
  "mask_threshold": 0.5,
  "n_eyes": 488,
  "localization_failed_count": 24,
  "full_disc_in_crop_exp1": 0.91598,
  "full_disc_in_crop_exp2": 0.91803,
  "full_disc_in_crop_mean": 0.91701,
  "g1_target": 0.95,
  "g1_criterion_met": false,
  "miss_exp1_count": 41,
  "miss_exp2_count": 40,
  "mean_disc_dice_exp1": 0.79207,
  "mean_disc_dice_exp2": 0.78616,
  "mean_disc_dice_avg": 0.78912,
  "mean_disc_iou_avg": 0.71237,
  "mean_bbox_iou_avg": 0.73383,
  "note": "Zero-shot evaluation ONLY. No PAPILA-informed tuning or retries performed (D4)."
}
```

### 4. Bug-Check Distribution (Read-Only Check Confirming Zero Coordinate/Flip Bug)

```text
All 488 disc_dice_exp1: min=0.0000 p05=0.0786 p10=0.3564 p50=0.9319 p90=0.9680 max=0.9835
Pass-both (447) disc_dice_exp1: min=0.2173 p05=0.4523 p50=0.9388 max=0.9835
High-Dice (>=0.80): 350/488 (71.7%)   High-Dice (>=0.90): 290/488 (59.4%)
OD misses (exp1): 20   OS misses (exp1): 21   Zero-dice (exp1): 24
```

- **Failure breakdown (`41` `exp1` misses / `40` `exp2` misses):**
  - **`24` empty predicted disc masks** (`disc_area_fraction = 0.0`, `Dice = 0.0`): `RET027OD`, `RET053OD`, `RET055OD`, `RET064OD`, `RET064OS`, `RET068OS`, `RET084OD`, `RET093OD`, `RET093OS`, `RET114OD`, `RET128OS`, `RET134OD`, `RET135OS`, `RET186OS`, `RET189OD`, `RET190OS`, `RET196OS`, `RET231OS`, `RET232OD`, `RET233OS`, `RET244OD`, `RET246OD`, `RET261OD`, `RET268OD`.
  - **`17` (`exp1`) / `16` (`exp2`) severely under-segmented masks** (`localized_ok = True`, `area_frac = 0.0012–0.0082`, `Dice = 0.07–0.36`, `bbox_iou = 0.05–0.21`): `RET027OS`, `RET055OS`, `RET069OS`, `RET084OS` (`exp1` only), `RET105OS`, `RET159OS`, `RET169OD`, `RET189OS`, `RET194OS`, `RET203OS`, `RET204OD`, `RET220OD`, `RET231OD`, `RET234OD`, `RET238OD`, `RET248OS`, `RET289OS`.

---

## Each pass criterion: PASS / FAIL with evidence file

| Criterion | Status | Evidence File / Reason |
|---|---|---|
| `D20`, `D11 §A`, `D14` amendments recorded & pushed | **`PASS`** | `ced11c1`, CI `51327890471` (`success`) |
| Chákṣu v2 archives downloaded, MD5/SHA-256 verified | **`PASS`** | `reports/wp3/chaksu_archive_provenance.json` |
| Chákṣu `1,345` images + `2,690` `STAPLE` masks paired, sized & polarity-checked | **`PASS`** | `reports/wp3/chaksu_mask_audit_summary.json` (`RGBA` `[0..255]`, `bg=0`/`fg=255`, `>127`) |
| Option A split (`85/15`, camera-stratified, `seed=42`, Bosch `P<n>` grouped, zero PAPILA) | **`PASS`** | `reports/wp3/chaksu_split_summary.json` (`split_hash` `9DE9A739...`) |
| Localiser & segmenter code + unit tests (`ruff` + `pytest` + CI) | **`PASS`** | `d588c4c`, CI `51332763470` (`success`, `61 passed`) |
| Chákṣu-only localiser training (`<= 10 h` GPU cap) | **`PASS`** | `reports/wp3/localizer_train_metrics.json` (`0.6013 h`, `val_dice=0.97686`) |
| **G1 zero-shot PAPILA v2 (`full_disc_in_crop_mean >= 0.95`)** | **`FAIL`** | `reports/wp3/g1_eval_summary.json` (**`0.91701`**, `exp1: 0.91598`, `exp2: 0.91803`; `24` empty + `17`/`16` under-segmented) |
| G1 human approval / WP4 | **`BLOCKED / NOT RUN`** | Stopped at G1 per `D4`; awaiting human decision |

---

## Deviations
1. **`D4` strictly enforced:** Master Plan §9 mentions one PAPILA-informed retry at G1, whereas approved `D4` forbids PAPILA-informed tuning/retries. **No retry was performed.**
2. **Chákṣu `STAPLE` PNG encoding:** All `2,690` `STAPLE` PNGs are `RGBA` grayscale (`R=G=B`, `min=0`, `max=255`) with anti-aliased edge pixels in `1..254`; thresholded strictly at `> 127` with `[0, 255]` and `0.002 <= fg_frac <= 0.15` guards.
3. **Training augmentation scope:** Localiser training used horizontal flip only (matching simple baseline; no colour/brightness/contrast/scale jitter), which is a plausible contributor to cross-camera (`Chákṣu` → `Topcon TRC-NW400`) shift — noted neutrally without tuning against PAPILA.
4. **Windows `pytest.exe` shim:** Blocked locally by Windows Application Control; ran `python -m pytest -q` locally (`61 passed`) and plain `pytest -q` on Ubuntu CI (`51332763470`: `success`).
5. **Chákṣu storage on Kaggle:** Saved as private kernel output `bharadwajakshith/glaucotrust-chaksu-v2-prep` (`chaksu_v2_staple.tar`) mounted via `kernel_sources` instead of a standalone dataset upload.

---

## Not done / problems
- **G1 failed (`0.91701 < 0.95`)** due to cross-camera/site domain shift (`24` empty predictions + `17`/`16` tiny under-segmented discs). Median disc Dice on PAPILA is high (`0.9319`, max `0.9835`), confirming no coordinate/flip bug.
- Segmenter (`classes=2`) training and `S0` evaluation belong to **WP5 / G3** and were **not** executed.
- `paper/draft.md` still references `REFUGE1` (update separately if requested).

---

## Questions for the human (G1 Decision Needed)
1. **Option 1 — Stop / re-scope (`D4` strict):** Accept G1 `FAIL` on Chákṣu-only single-pass localiser and decide whether to add a second *independently licensed* external dataset (e.g., revisit REFUGE1 email approval or another `CC BY 4.0` fundus disc dataset).
2. **Option 2 — One blind external-only re-train (no PAPILA tuning, still within `D4` spirit):** Add standard **domain-randomisation augmentations** (colour/brightness/contrast/gamma jitter, random scale/rotation/blur) justified purely by general cross-camera robustness (evaluated on Chákṣu val only, fixed before a single re-eval on PAPILA), explicitly recorded as a new `DECISIONS.md` entry before running.
3. **Option 3 — Proceed to WP4 with explicit G1 deviation:** Override G1 threshold (e.g., keeping all `24` localisation failures counted as errors per `D9`) — requires explicit human approval and `DECISIONS.md` deviation entry.


---

## Side-by-Side Comparison: WP3 v1 (`FAIL`) vs Single Approved `D21` Retry (`PASS` / G1 **`APPROVED`** per `D22`)

> **Disclosure:** `D21` (`docs/DECISIONS.md`) amended `D4` for **G1 only** (Master Plan §9 single PAPILA-informed retry). `D4` remains strictly in force for **G3**. The v1 `FAIL` files (`localizer_train_metrics.json`, `g1_eval_summary.json`, `g1_eval_per_eye.csv`) are **byte-for-byte unchanged**. All `D21` outputs are saved beside them as `localizer_d21_train_metrics.json`, `g1_d21_eval_summary.json`, and `g1_d21_eval_per_eye.csv`. *(Note: the raw JSON `"note"` field in `g1_d21_eval_summary.json` is the verbatim string emitted by `eval_localiser.py`; as disclosed here and in `D21`/`D22`, `D21` was the single PAPILA-informed retry decision.)*

| Metric | WP3 v1 (`flip_only`) | WP3 `D21` Retry (`d21_g1_retry`) |
|---|---:|---:|
| Code commit | `d588c4c` | `313cf02` (CI `51540196503`: `success`) |
| Kaggle kernel (private, T4) | `glaucotrust-wp3-localizer-g1` **v1** | `glaucotrust-wp3-localizer-g1-d21` **v1** |
| Config hash | `9EAA1350491647C2...` | `3114AE8E13A77F50...` |
| Checkpoint SHA-256 (private on Kaggle) | `6A096AB485DE8974...` | `36A5C493D71904C8...` |
| Chákṣu split hash / seed / loss / thr / crop | `9DE9A739...` / `42` / `0.5*Dice+0.5*BCE` / `0.5` / `3.0` | **Identical** |
| Best epoch / epochs run | `18 / 33` | `36 / 51` |
| Train wall time (hours) | `0.6013` | `0.9457` (cap `3.0 h`) |
| Chákṣu val Dice (mean) | `0.97686` | `0.97739` |
| Chákṣu val Dice (`Bosch` / `Forus` / `Remidio`) | `0.97776` / `0.97631` / `0.97680` | `0.97689` / `0.97762` / `0.97744` |
| **`full_disc_in_crop_exp1`** | `0.91598` (`447/488`) | **`0.99385` (`485/488`)** |
| **`full_disc_in_crop_exp2`** | `0.91803` (`448/488`) | **`0.99385` (`485/488`)** |
| **`full_disc_in_crop_mean` (target `>= 0.95`)** | **`0.91701` (`FAIL`)** | **`0.99385` (`PASS`)** |
| Localisation failures (`area_frac < 0.001`) | `24` | **`3`** (`RET055OD`, `RET093OD`, `RET268OD`) |
| Crop-missed-GT (with `localized_ok = True`) | `17` (`exp1`) / `16` (`exp2`) | **`0` / `0`** |
| Mean disc Dice (`exp1` / `exp2` / avg) | `0.79207` / `0.78616` / `0.78912` | **`0.92492` / `0.88743` / `0.90618`** |
| Mean disc IoU (avg) | `0.71237` | **`0.83753`** |
| Mean bbox IoU (avg) | `0.73383` | **`0.85338`** |
| **G1 Gate Status** | **`FAIL`** (preserved) | **`APPROVED` (`D22`, `2026-12-24`)** |

- **GPU quota (`D21` session):** `4525.532s` → `8771.221s` used out of `108000s` (`+4245.689s` ≈ **`1.179 h`** consumed; **`27.564 h`** remaining of `30.00 h/wk`, refresh `2026-12-26T00:00:00.000Z`).
- **Remaining 3 failed-localisation eyes:** `RET055OD`, `RET093OD`, `RET268OD` (kept in all WP4/WP5/WP7 denominators as `"rejected_no_pred"` / `Dice = 0, IoU = 0` per `D9` and `D11 §C`).
