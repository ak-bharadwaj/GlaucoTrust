# GlaucoTrust — Dataset Acquisition & Verification Automation Report

- **Date:** `2026-12-21`
- **Workspace:** `D:\GlaucoTrust` (`branch: main`, HEAD `fb128ce` + uncommitted changes pending diff review)
- **Scope:** Preparation, official metadata/licence checks, download/validation scripting, and live Kaggle quota verification only. **Zero datasets downloaded, zero accounts registered, zero terms accepted, zero running Kaggle sessions stopped/modified, zero WP0/WP1 code written, zero models trained, zero commits made.**

---

## 1. Completed Automated Tasks

| Area | Task Completed | Result |
|---|---|---|
| **PAPILA v2** | Official Figshare REST API v2 full metadata check (`14798004/versions/2`) | Confirmed `is_public: true`, `is_embargoed: false`, `is_confidential: false`, `status: "public"`, `DOI: 10.6084/m9.figshare.14798004.v2`, `PAPILA.zip` = **`590,857,635 B`**, `supplied_md5 == computed_md5 == 7d73fc5157d44b221a62ed5a4baf3779`, `license: {value: null, name: null, url: null}`. |
| **PAPILA v2** | HTTP `HEAD` accessibility probe on `https://ndownloader.figshare.com/files/35013982` (NO download) | **`HTTP 302`** redirect to pre-signed Cloudflare R2 attachment URL (`WWW-Authenticate: None`). Direct public download is technically possible without auth — **NOT executed** per Master Plan §2 Rule 8 human-controlled download policy. |
| **PAPILA v1 vs v2** | Metadata comparison between v1 and v2 | v2 is **`+11,088 B`** larger with distinct MD5 (`edc0e3ae867bf5f55053b27cbfcdd774` → `7d73fc5157d44b221a62ed5a4baf3779`) and updated description adding `10.1038/s41597-022-01388-1` + citation notice. |
| **PAPILA v2** | Prepared human-run downloader | `tools/download_papila_v2.py` — refuses to run without `--i-verified-official-licence` (tested: exit `2`), streams to `.part`, checks exact size & MD5 + computes SHA-256, refuses overwrite. |
| **REFUGE1** | Inspected official `QandA/` FAQ, `/Rules/`, `arXiv:1910.03667`, and `ignaciorlando/refuge-evaluation` README | Verified FAQ Q4/A3 permits research publication with citation; truthful non-anonymous registration required (no abbreviations). Identified **`400` annotated training images** (`Zeiss Visucam 500`, `2124×2056`, 7-expert majority-vote masks) separately from the two **`400`-image test subsets** (`400` offline test + `400` online test, `Canon CR-2`, `1634×1634`; conflicting wording in paper on offline test labels, README notes *"you only have access to the training data"*). Mask format: grayscale **BMP** (`0` cup, `128` disc ring, `255` background). Patient IDs not documented in paper. |
| **REFUGE2 & G1020** | Maintained exclusions | **REFUGE2** excluded (`D2`). **G1020** marked `UNAVAILABLE` (official host `404`/`403`, zero formal licence text in `arXiv:2006.09158`, no third-party mirrors). **Master Plan §4 REFUGE1-only fallback recorded.** |
| **Post-download validator** | Built & tested reusable read-only validator | `tools/verify_raw_datasets.py` — checks sizes/MD5/SHA-256, safe ZIP listing (zip-slip check), CRC (`testzip()`), folder layout, image readability, missing annotations, REFUGE BMP mask pixel values (`{0, 128, 255}`), `LICENSE`/`README` hits, and warns on excluded `g1020`/`refuge2` paths. Tested via `py_compile`, `ruff`, empty `data/raw/`, and temp synthetic ZIP (`exit 2` warning verified). |
| **Kaggle quota** | Live authenticated quota API check (`2026-12-21T13:02:49Z`) | `totalTimeAllowed: "21600s"` (`6.000 h`), `timeUsed: "1355.104.0s"` (`0.376 h`), `timeReserved: "0s"`, remaining **`20,244.90s` (`5.624 h`)**, refresh `2026-12-26T00:00:00.000Z`, `isPayToScaleEnabled: false`. `glaucotrust-env-setup-py312` = `COMPLETE`; `notebookd782165caf` = `404` on status API (interactive UI session not exposed). |

---

## 2. Official Download Sources & Permission Status

| Dataset | Official URL / DOI | Licence / Permission Status | Destination |
|---|---|---|---|
| **PAPILA v2** | `https://figshare.com/articles/dataset/PAPILA/14798004/2` (`10.6084/m9.figshare.14798004.v2`) | **`GPL 3.0+`** (UPCT research portal & NLM Dataset Catalog; paper `PMC9184612` is **`CC BY 4.0`**; Figshare API returns `null` — **discrepancy retained**). Public direct link verified via `HEAD` (`302`), **not downloaded by agent**. | `D:\GlaucoTrust\data\raw\papila\` |
| **REFUGE1** | `https://refuge.grand-challenge.org/` (`QandA/`, `Rules/`) | Official FAQ explicitly permits research publication with citation; truthful **non-anonymous registration** required (no abbreviations). `/Download/` & `/REFUGE2018/` HTTP `403`. | `D:\GlaucoTrust\data\raw\refuge1\` |
| **REFUGE2** | — | **EXCLUDED (`D2`)** | Do **not** place in `data/raw/` |
| **G1020** | Paper cited `https://www.dfki.uni-kl.de/g1020` (`404`) | **`UNAVAILABLE`** (no verified explicit licence; no mirrors). **Master Plan §4 REFUGE1-only fallback applied.** | Do **not** place in `data/raw/` |

---

## 3. Archive Verification Scripts Prepared

| Script | Purpose | Behaviour Guarantee |
|---|---|---|
| [download_papila_v2.py](file:///D:/GlaucoTrust/tools/download_papila_v2.py) | Optional human-run downloader for official PAPILA v2 `PAPILA.zip` | Refuses without `--i-verified-official-licence` (`exit 2`); streams to `.part`; verifies `590,857,635 B` + MD5 `7d73fc5157d44b221a62ed5a4baf3779`; logs SHA-256; never overwrites verified file. |
| [verify_raw_datasets.py](file:///D:/GlaucoTrust/tools/verify_raw_datasets.py) | Reusable read-only validator for `papila/` and `refuge1/` | Never downloads, edits, or deletes files; detects zip-slip, bad CRC, corrupt images, missing contours/masks, non-standard mask pixel values, `LICENSE`/`README` files, and excluded `g1020`/`refuge2` directories. |

*(Placed in `tools/` — keeping `scripts/` untouched for authorized WP0 `scripts/audit.py`.)*

---

## 4. Kaggle Quota Findings (Docs vs API)

| Source | Reported Weekly GPU Quota | Notes |
|---|---|---|
| Official Kaggle docs (`https://www.kaggle.com/docs/efficient-gpu-usage`) | **30 hours / week** (typical) | Resets weekly; varies with demand/resources |
| Live API (`2026-12-20` v1 pre-check) | `21600s` (`6.000 h`), used `356.58s` | `isPayToScaleEnabled: false` |
| Live API (`2026-12-20` post-v2, `kaggle_quota_v2_after.json`) | `21600s` (`6.000 h`), used `1157.84s` | `5.678 h` remaining |
| Live API (`2026-12-21T13:02:49Z`, latest) | `21600s` (`6.000 h`), used **`1355.10s`** (`+197.27s`) | **`5.624 h` remaining**, refresh `2026-12-26T00:00:00.000Z` |

**Unresolved account-level discrepancy:** Why this account's API reports `6.000 h` instead of the documented typical `30 h/wk` cannot be determined via API alone. **The Master Plan §6 60 GPU-hour experiment threshold is NOT altered.**

---

## 5. Exact Commands for the Human (After Reviewing Terms)

```powershell
# 1. (Optional) Download official PAPILA v2 after visually confirming terms on Figshare:
py D:\GlaucoTrust\tools\download_papila_v2.py --i-verified-official-licence

# 2. Extract D:\GlaucoTrust\data\raw\papila\PAPILA.zip into D:\GlaucoTrust\data\raw\papila\
#    (keep original PAPILA.zip untouched).

# 3. Register truthfully on https://grand-challenge.org/, accept REFUGE1 terms personally,
#    download REFUGE1 archives (NOT REFUGE2), and extract into D:\GlaucoTrust\data\raw\refuge1\.

# 4. Run the read-only validator on both datasets:
py D:\GlaucoTrust\tools\verify_raw_datasets.py --output D:\GlaucoTrust\data\raw\_validation_report.json
```

---

## 6. Human-Only Actions & Remaining WP0 Blockers

1. Visually confirm **PAPILA v2** terms on `https://figshare.com/articles/dataset/PAPILA/14798004/2` (plus archive `LICENSE`/`README` after extraction) and download `PAPILA.zip`.
2. Complete **REFUGE1** truthful non-anonymous registration, accept terms, download archives into `D:\GlaucoTrust\data\raw\refuge1\`, and run `tools/verify_raw_datasets.py`.
3. Check Kaggle UI **Settings → Quotas** (resolving 30 h docs vs 6 h API) and **Active Events** (stop any idle interactive GPU session if unused).
4. Review and approve the uncommitted diff across `docs/DECISIONS.md`, `reports/*`, and `tools/*`.
5. Provide separate written **WP0 authorization** (template in `reports/HUMAN_ACTION_PACKET.md`).

**STOPPED — waiting for human review of the proposed diff and completion of human-only actions.**
