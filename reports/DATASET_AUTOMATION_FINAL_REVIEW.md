# GlaucoTrust — Dataset Acquisition Automation Final Review Report

- **Date:** `2026-12-21`
- **Workspace:** `D:\GlaucoTrust` (`branch: main`)
- **Automation commit:** `1e8b28099a8bb15c30b38e307d58d604cd28c450` (`1e8b280`)
  - Subject: `chore(data-prep): add hardened PAPILA v2 downloader, raw dataset validator, and closeout docs`
  - Prior HEAD: `fb128ce86d9c7ee7d69f0697f8378a5c53c68a91` (`fb128ce`)
- **Scope:** Line-by-line review, hardening, synthetic testing, consistency updates, and commit of acquisition automation & documentation only. **No datasets downloaded, no accounts registered, no terms accepted, no private credentials used, no Kaggle sessions stopped, no Master Plan/Playbook edits, no WP0/WP1 started, no models trained.**

---

## 1. Line-by-Line Review & Security Verification

### `tools/download_papila_v2.py` (`193` lines, `6,647 B`)
| Requirement | Status | Implementation Evidence |
|---|---|---|
| Explicit human licence-verification flag (not term acceptance) | **`PASS`** | Renamed `--i-confirm-terms` → **`--i-verified-official-licence`**; docstring, `--help`, and refusal stderr explicitly state it records human verification, not automated acceptance of legal terms. Refuses without flag (`exit 2`). No stale `--i-confirm-terms` references remain anywhere. |
| Official PAPILA v2 source only | **`PASS`** | Hardcoded `OFFICIAL_URL = "https://ndownloader.figshare.com/files/35013982"`, `OFFICIAL_DOI = "10.6084/m9.figshare.14798004.v2"`. |
| HTTPS enforced on initial URL & redirects | **`PASS`** | `_validate_https()` + `_HttpsOnlyRedirectHandler` reject any non-HTTPS URL or redirect. |
| Exact size & MD5 verification + SHA-256 | **`PASS`** | Verifies `590,857,635` bytes and MD5 `7d73fc5157d44b221a62ed5a4baf3779`; computes & prints uppercase SHA-256. |
| Safe temporary file & atomic finalization | **`PASS`** | Exclusive create (`part.open("xb")`) refuses pre-existing `.part`; `flush()` + `os.fsync()`; re-checks `not target.exists()` then `os.replace(part, target)` on same filesystem. On mismatch, preserves `.part` without finalizing or deleting. |
| Never overwrites existing archive | **`PASS`** | If `PAPILA.zip` exists, verifies hashes and returns `action: "refused_overwrite"` (zero modification). |
| Never extracts or deletes original archive | **`PASS`** | `"extracted": False`; zero `zipfile` extraction or `unlink`/`rmtree` calls. |

### `tools/verify_raw_datasets.py` (`367` lines, `14,393 B`)
| Requirement | Status | Implementation Evidence |
|---|---|---|
| Detects corrupt archives & bad CRC | **`PASS`** | Catches `zipfile` exceptions (`zip_readable: False, crc_ok: False`) and runs `zf.testzip()` CRC verification. |
| Checks ZIP path traversal & symlinks | **`PASS`** | `is_unsafe_member()` flags `absolute_path` (leading `/` or drive letter `C:`), `parent_traversal` (`..`), and POSIX `symlink` (`stat.S_IFLNK`). |
| Verifies image readability & mask pixel values | **`PASS`** | Opens & `im.load()`s every image via Pillow; reports unreadable count/samples, resolutions, modes; checks grayscale/converted mask values against REFUGE1 `{0, 128, 255}` encoding and flags non-standard masks. |
| Checks REFUGE1 `400 / 400 / 400` subsets separately | **`PASS`** | `_classify_refuge1_subset()` buckets `training`, `offline_test`, `online_test` (each with `expected_fundus_count: 400`), plus `test_unclassified` and `unclassified` so zero files are hidden. |
| Reports missing masks/annotations without silently excluding | **`PASS`** | Reports PAPILA `missing_expected_contour_count` + samples (`_disc_exp1`, `_cup_exp1`, `_disc_exp2`, `_cup_exp2`) and per-subset REFUGE1 `fundus_without_matching_mask_count` + samples. |
| Strictly read-only / preserves originals | **`PASS`** | Never writes inside `--raw-root`; optional `--output` writes JSON report only where specified. Synthetic test confirmed all pre/post SHA-256 hashes identical. |
| Excluded dataset guard (`G1020`, `REFUGE2`) | **`PASS`** | Warns and exits `2` if `g1020` or `refuge2` paths appear under `data/raw/`. |

---

## 2. Preserved Discrepancies & Report Corrections
- **REFUGE1 `400 / 400 / 400` division:** Corrected across `reports/WP0_READINESS_REPORT.md`, `reports/HUMAN_ACTION_PACKET.md`, and `reports/DATASET_ACQUISITION_AUTOMATION_REPORT.md` (matching `reports/DATASET_PERMISSION_AUDIT.md`, `docs/DECISIONS.md`, and `reports/READINESS_CLOSEOUT.md`).
- **PAPILA Figshare API `null`-licence discrepancy:** Preserved alongside `GPL 3.0+` (UPCT research portal & NLM Dataset Catalog) and article `CC BY 4.0`.
- **Kaggle `6 h` API (`21600s`, `5.624 h` left) vs `30 h/wk` official docs discrepancy:** Preserved; `60 GPU-h` threshold untouched.
- **G1020:** Excluded (`UNAVAILABLE`), Master Plan §4 REFUGE1-only fallback applied, zero third-party mirrors used.
- **REFUGE2:** Excluded (`D2`).

---

## 3. Verification Test Results (`2026-12-21`)

| Check | Result |
|---|---|
| `py -m py_compile tools/download_papila_v2.py tools/verify_raw_datasets.py` | **`PASS`** (`exit 0`) |
| `py -m ruff check tools/download_papila_v2.py tools/verify_raw_datasets.py` | **`PASS`** (`All checks passed!`, `exit 0`) |
| Stale `--i-confirm-terms` scan across `tools/`, `reports/`, `docs/` | **`PASS`** (`NO_STALE_FLAG_REFS`) |
| Downloader refuses without `--i-verified-official-licence` | **`PASS`** (`exit 2`) |
| Downloader refuses overwrite & preserves existing archive bytes | **`PASS`** (`action: refused_overwrite`, SHA-256 unchanged) |
| Validator: corrupt ZIP, bad CRC, zip-slip (`..`), abs path, symlink | **`PASS`** |
| Validator: corrupt image, missing PAPILA contours (`7/8` flagged) | **`PASS`** |
| Validator: REFUGE1 `training` / `offline_test` / `online_test` subsets, `{0, 128, 255}` vs non-standard mask (`200`), missing mask | **`PASS`** |
| Validator: excluded `g1020` warning (`exit 2`) & zero file modification (SHA-256 identical) | **`PASS`** |
| Validator on empty real `D:\GlaucoTrust\data\raw` | **`PASS`** (`status: missing`, `exit 0`) |
| `docs/GlaucoTrust Master Plan.md` vs `073c93a` | **`PASS`** (`17,155 B`, `C6E647394300E218F50857708625857E66F8916061DF829752E66D82B358819E`) |
| `GlaucoTrust_Antigravity_Execution_Playbook.md` vs `073c93a` | **`PASS`** (`28,973 B`, `E8B6B0865889CD423958BF8BACA905CD97C81F8FFABB6BA9BD1EF9CA6DA0CE43`) |
| `D:\GlaucoTrust\data\raw\` empty (`DATA_RAW_COUNT`) | **`PASS`** (`0`) |
| `env/kaggle/evidence/` raw blobs vs `HEAD` | **`PASS`** (`EVIDENCE_MISMATCHES: []`) |
| Secret scan across working tree | **`PASS`** (`SECRET_HITS: []`) |

---

## 4. Final File List & SHA-256 Evidence (Commit `1e8b280`)

`9 files changed, 973 insertions(+), 73 deletions(-)` — zero unrelated files, zero datasets, zero patient images, zero credentials staged.

| File | Bytes | SHA-256 |
|---|---:|---|
| `tools/download_papila_v2.py` | 6,647 | `594CB48E67471CF8BC281319148AC57983E5F183D1506678A69941F65AD59BDD` |
| `tools/verify_raw_datasets.py` | 14,393 | `FFBAFD08A9D429F420CCFDE2D5BF5B7668DE92994E3283E58F7AA5860A8DFF71` |
| `docs/DECISIONS.md` | 21,069 | `F25B112BB087CED1E8191E66C3113F6CD4DFF5C92EB1F04F87670C56FE401B7A` |
| `reports/DATASET_PERMISSION_AUDIT.md` | 20,342 | `5F618171FB5277F48CAAB76A002FA7432A630DA889B2F5534A3EE894AE7448C4` |
| `reports/HUMAN_DECISION_BRIEF.md` | 6,402 | `C2792CBCFF808A72B32F6B3DE2FA74957187195EB04686F0CB5B02D38B77CB50` |
| `reports/WP0_READINESS_REPORT.md` | 5,391 | `2E51C5FCD779A790361EF0A61BEB749E339FCACC5FB1C032649907FE5077F15F` |
| `reports/READINESS_CLOSEOUT.md` | 15,245 | `77CCB39030D10BADEEA46FD8A56673939EB190E09C83EEBBC3163299AE07CDDA` |
| `reports/HUMAN_ACTION_PACKET.md` | 5,468 | `163DE92B8449654BCDFA7FDF9932D043B4FFA372713BD9366D37B17F8E9BB0F5` |
| `reports/DATASET_ACQUISITION_AUTOMATION_REPORT.md` | 8,279 | `18C10F58F1F9473020F4E3D00FF0CD7E524917DF8DAC68E9ADCB37798E408F0D` |

---

## 5. Commit Summary & Next Step

- **Automation commit:** `1e8b28099a8bb15c30b38e307d58d604cd28c450` (`1e8b280`)
- **This final review report:** committed immediately after `1e8b280` as a standalone docs commit so the working tree is clean (`nothing to commit, working tree clean` on `main`).
- **Next step:** Human executes Steps 1–3 & Step 6 in `reports/HUMAN_ACTION_PACKET.md` (verify PAPILA v2 licence & download, register truthfully & download REFUGE1, run `tools/verify_raw_datasets.py`, check Kaggle UI quota / Active Events, and send separate written WP0 authorization).
