# GlaucoTrust — Dataset Permission Audit

- **Date checked:** `2026-12-21` (updated with independently verified official sources)
- **Workspace:** `D:\GlaucoTrust`
- **Scope:** Official source and licence investigation only. No accounts registered, no terms accepted, no datasets or patient images downloaded, and no third-party mirrors (Kaggle, Hugging Face, GitHub re-uploads, etc.) accepted as proof of licence.
- **Overall status:**
  - **PAPILA:** `GPL 3.0+` dataset licence recorded from official UPCT research portal and NLM Dataset Catalog (distinct from paper's `CC BY 4.0`); Figshare API `null`-licence discrepancy retained; final human download/archive `LICENSE` confirmation pending.
  - **REFUGE1:** Official `QandA/` FAQ explicitly permits research publication with citation under truthful non-anonymous registration rules; **user registration and download pending**.
  - **REFUGE2:** **Excluded** (per `D2` in `docs/DECISIONS.md`).
  - **G1020:** **UNAVAILABLE** (no verified explicit dataset licence; official DFKI host `404`/`403`). **Master Plan §4 REFUGE1-only fallback applied.**

---

## Summary Table

| Dataset | Official Repository / Host | Associated Paper Licence | Dataset Licence Established? | Academic Research Permission | Redistribution / Modification | Registration / Access | Status |
|---|---|---|---|---|---|---|---|
| **PAPILA** | Figshare `https://figshare.com/articles/dataset/PAPILA/14798004` (`10.6084/m9.figshare.14798004.v2`; v1 cited in paper) | **CC BY 4.0** (*Sci Data* `10.1038/s41597-022-01388-1` & 2024 correction) | **`GPL 3.0+`** (official UPCT research portal & NLM Dataset Catalog; **Figshare REST API v2 returns `null` — discrepancy retained**) | Intended for scientific/research use per paper *Usage Notes* & `GPL 3.0+` listing (distinct from article's `CC BY 4.0`) | Copyleft obligations if `GPL 3.0+` applies — never commit dataset files to Git; confirm any archive `LICENSE`/`README` | Public listing (`PAPILA.zip`, `590,857,635 B`, v2); HTML page returned HTTP `202` empty body to script | **HUMAN CONFIRMATION & DOWNLOAD PENDING** |
| **REFUGE1 (MICCAI 2018)** | `https://refuge.grand-challenge.org/` (`QandA/`: `https://refuge.grand-challenge.org/QandA/`, `Rules/`: `https://refuge.grand-challenge.org/Rules/`) | ArXiv preprint (`1910.03667`) / *MedIA* 2020 (article terms, distinct from data) | **Official FAQ permits publication with citation** (no standalone CC/GPL string on `/Rules/` or `arXiv:1910.03667`) | **Explicitly permitted for research publication with citation** (verified verbatim on official `QandA/` Q4/A3) | Not stated on `/Rules/` or `QandA/`; never redistribute raw/derived images | **Truthful, non-anonymous** Grand Challenge registration required (no abbreviations); `/Download/` & `/REFUGE2018/` returned HTTP `403` | **REGISTRATION & DOWNLOAD PENDING** |
| **REFUGE2 (MICCAI 2020)** | `https://refuge.grand-challenge.org/` | Preprint (`arXiv:2202.08994`, mentions `CC BY-NC-ND`) | **NOT USED — EXCLUDED** (do not infer dataset permission from preprint) | N/A — excluded per `D2` | N/A — excluded per `D2` | `/REFUGE2Download/` returned HTTP `403` | **EXCLUDED (`D2`)** |
| **G1020** | Paper cites `https://www.dfki.uni-kl.de/g1020` (HTTP **`404`** on `2026-12-21`) | IEEE IJCNN 2020 / arXiv `2006.09158` (paper terms, distinct from data) | **NONE / UNKNOWN** (no licence stated in paper; official host URLs unreachable: `404` / `403`) | Paper invites *"research community to utilise this dataset"* — **not a verified explicit licence** | **UNKNOWN** | Official URL `404`; `dfki.de/SDS-Info/G1020/` returned `403`. **Third-party mirrors NOT used.** | **UNAVAILABLE — REFUGE1-ONLY FALLBACK APPLIED** |

---

## 1. PAPILA

### Official Sources Checked / Recorded (`2026-12-21`)
- **Official dataset page (v2 DOI recorded):** `https://figshare.com/articles/dataset/PAPILA/14798004` — **DOI: `10.6084/m9.figshare.14798004.v2`** (HTML fetch returned HTTP `202` empty body to automated client — anti-bot/JS gate; not bypassed)
- **Official Figshare REST API v2 (metadata only, no file download):**
  - `https://api.figshare.com/v2/articles/14798004` (v2, DOI `10.6084/m9.figshare.14798004.v2`, modified `2022-05-31T12:54:23Z`)
  - `https://api.figshare.com/v2/articles/14798004/versions/1` (v1, DOI `10.6084/m9.figshare.14798004.v1`, published `2022-04-29T09:26:31Z`)
- **Official UPCT research portal & NLM Dataset Catalog:** Recorded from independent verification reported by the project owner (`2026-12-21`) as listing **`GPL 3.0+`** for the PAPILA dataset (exact portal item URLs to be archived alongside any human screenshot; *Universidad Politécnica de Cartagena* portal `upct.es`, NLM Dataset Catalog `datasetcatalog.nlm.nih.gov`).
- **Official paper XML (NCBI E-utilities):** `https://pmc.ncbi.nlm.nih.gov/articles/PMC9184612/` (*Scientific Data* **9**, 291, 2022, DOI `10.1038/s41597-022-01388-1`)
- **2024 Author Correction XML (NCBI E-utilities):** `https://pmc.ncbi.nlm.nih.gov/articles/PMC11024128/` (*Scientific Data* **11**, 391, 17 April 2024, DOI `10.1038/s41597-024-03175-6`)
- **UM portal link (from Master Plan Sources):** `https://portalinvestigacion.um.es/documentos/668fc47cb9e7c03b01bdee0a` (direct TLS request failed: *"An unexpected error occurred on a send"*; owner-provided record lists `GPL 3.0+`)

### Paper Licence vs Dataset Licence
- **Research paper licence (verified in PMC9184612 & PMC11024128 XML):** **CC BY 4.0**
  > *"© The Author(s) 2022, corrected publication 2024 ... Open Access This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons license, and indicate if changes were made."*
  - This explicitly covers **the article** (and third-party material included in the article), **not** automatically the external Figshare zip archive (`PAPILA.zip`, 590,857,635 B).
- **Dataset licence (`GPL 3.0+` recorded; Figshare API discrepancy retained):**
  - The **official UPCT research portal** and **NLM Dataset Catalog** (along with `portalinvestigacion.um.es`) list the dataset licence as **`GPL 3.0+`** (GNU General Public License v3.0 or later) — **distinct from the paper's `CC BY 4.0` licence**.
  - **Discrepancy retained:** Official **Figshare REST API v2** returns **`null`** on both version 1 and version 2 (`10.6084/m9.figshare.14798004.v1` and `.v2`):
    ```json
    "license": {
      "value": null,
      "name": null,
      "url": null
    }
    ```
  - Figshare API `description` mentions no licence name; it says:
    > *"Please cite the article and not the figshare repository."*
  - Note: we did **not** use Kaggle or third-party mirrors as proof.
  - **Target DOI recorded:** **`10.6084/m9.figshare.14798004.v2`** (modified `2022-05-31T12:54:23Z`; paper cites `.v1`).
  - **Public download accessibility (`HEAD` check only, NO download):** `api.figshare.com/v2/articles/14798004/versions/2` reports `is_public: true`, `is_embargoed: false`, `is_confidential: false`, `status: "public"`, `download_url: "https://ndownloader.figshare.com/files/35013982"`. HTTP `HEAD` returned **`302`** redirecting to a pre-signed Cloudflare R2 attachment URL (`WWW-Authenticate: None`). Direct public download is therefore **technically possible without registration**, **but** per Master Plan §2 Rule 8 human-controlled download policy, **`PAPILA.zip` was NOT downloaded by the agent**. Human-run script prepared at `tools/download_papila_v2.py` (requires `--i-verified-official-licence`).
- **PAPILA v1 vs v2 Figshare API metadata diff (checked `2026-12-21`, metadata only):**
  | Field | v1 (`10.6084/m9.figshare.14798004.v1`) | v2 (`10.6084/m9.figshare.14798004.v2`) |
  |---|---|---|
  | Published / Modified (UTC) | `2022-04-29T09:26:31Z` / `2022-05-31T12:54:23Z` | `2022-05-06T09:55:23Z` / `2022-05-31T12:54:23Z` |
  | File ID / Name | `28454352` / `PAPILA.zip` | `35013982` / `PAPILA.zip` |
  | Archive Size (bytes) | `590,846,547` | **`590,857,635` (`+11,088 B`)** |
  | Computed MD5 | `edc0e3ae867bf5f55053b27cbfcdd774` | `7d73fc5157d44b221a62ed5a4baf3779` |
  | API `license` object | `null / null / null` | `null / null / null` |
  | Description | `253` chars (base summary only) | `596` chars (adds `10.1038/s41597-022-01388-1` link & *"Please cite the article and not the figshare repository."*) |
  - Because size and MD5 differ (`+11,088 B`), WP0 `scripts/audit.py` must verify the downloaded archive matches **v2** MD5/SHA-256 and inspect whether any `LICENSE`/`README`/data file changed inside.
  - **2024 Author Correction (`PMC11024128`) verified verbatim:** Funding acknowledgement only; **does not** alter labels, images, masks, or dataset licence:
    > *"Correction to: Scientific Data 10.1038/s41597-022-01388-1, published online 9 June 2022 In the Acknowledgements section, the funding source should have read ‘This work has been partially funded through the Spanish National projects AES2017-PI17/00771 and AES2017-PI17/00821 by Instituto de Salud Carlos III and by European Union (ERDF/ESF, “A way to make Europe”/ “Investing in your future”) and through regional project 20901/PI/18 by Fundación Séneca’. The original article has been corrected."*

### Raw Label & Count Reference from Paper (Not Yet Verified Against Local Files)
- **Data Records** (PMC9184612 XML):
  > *"The diagnosis (0 stands for healthy, 1 for glaucoma, and 2 for suspicious)"*
- **Table 4 eye counts** (PMC9184612 XML):
  - Healthy: `170` OD + `163` OS = **`333`**
  - Glaucoma: `40` OD + `47` OS = **`87`**
  - Suspicious: `34` OD + `34` OS = **`68`**
  - Total: **`488`** eyes (`244` patients); `2 × 2 × 2 × 244 = 1,952` contour text files.
  - Camera: `Topcon TRC-NW400` (non-mydriatic retinal camera; Table 2).

### Permissions, Restrictions & Human Confirmation Needed
- **Academic research permission:** Paper *Usage Notes* states resources are intended *"for researchers in the scientific community who develop computer tools to assist clinicians in, for example, diagnosing patients from fundus images or clinical data, optic disc and optic cup segmentation"*, **but** the actual Figshare licence field returned `null` via API and search snippets mention `GPL 3.0+`.
- **Redistribution & modification:** **UNKNOWN** until the human confirms the rendered Figshare dataset page (`https://figshare.com/articles/dataset/PAPILA/14798004`) and checks any `LICENSE` / `README` file inside `PAPILA.zip` (note: if GPL 3.0+ actually applies to the dataset, redistribution/copyleft obligations must be reviewed carefully).
- **Access/version note:** Paper cites `.v1`; Figshare API latest is `.v2` (`2022-05-31`). Human must confirm which version is downloaded and record its exact DOI and checksum in WP0.
- **Explicit human confirmation required (Master Plan §4):** Open the official Figshare page and `portalinvestigacion.um.es` in a browser, record a screenshot/quote of the exact displayed licence, and confirm academic use is permitted (per §4: *"If academic use is not permitted, stop the project and re-scope"*).

---

## 2. REFUGE (REFUGE1 vs REFUGE2)

### Official Sources Checked (`2026-12-21`)
- **Official challenge home:** `https://refuge.grand-challenge.org/` (HTTP `200`)
- **Official rules page:** `https://refuge.grand-challenge.org/Rules/` (HTTP `200`)
- **Official FAQ (`Q And A`) page:** `https://refuge.grand-challenge.org/QandA/` (HTTP `200` — **directly retrieved and verified verbatim**)
- **Gated pages:**
  - `https://refuge.grand-challenge.org/REFUGE2018/` → HTTP **`403 Forbidden`**
  - `https://refuge.grand-challenge.org/Download/` → HTTP **`403 Forbidden`**
  - `https://refuge.grand-challenge.org/REFUGE2Download/` → HTTP **`403 Forbidden`**
  - `https://refuge.grand-challenge.org/REFUGE2Details/` → HTTP **`403 Forbidden`**
- **Associated papers (text metadata only, no datasets downloaded):**
  - REFUGE1: `https://arxiv.org/abs/1910.03667` (Orlando et al., *Medical Image Analysis* 59, 101570, 2020)
  - REFUGE2: `https://arxiv.org/abs/2202.08994` (Fang et al., *REFUGE2 Challenge*, 2022 — **EXCLUDED per `D2`**)

### REFUGE1 Dataset Split Distinction (400 Annotated Training vs 800 Test)
- **REFUGE1 (`arXiv:1910.03667`, Table 2):** `1,200` colour fundus photographs total:
  - **`400` annotated training images** (`Zeiss Visucam 500`, `2124×2056`; public clinical labels `40/360` + OD/OC majority-vote ground truth from **7 experts**, quality-checked by 1 senior specialist; grayscale **BMP** mask encoding: **`0` = optic cup**, **`128` = optic disc ring**, **`255` = background** — usable for localiser & segmenter training).
  - **`800` test images** (`Canon CR-2`, `1634×1634`): split into **`400` offline test** (`40/360`) and **`400` online test** (`40/360`). *(Note: `arXiv:1910.03667` states offline test labels are public in one section and private in another, while `ignaciorlando/refuge-evaluation` README notes "Since you only have access to the training data..."; **patient IDs are not documented in `arXiv:1910.03667`**. Exact usable files and mask presence will be verified by `tools/verify_raw_datasets.py` immediately after human download.)*
- **REFUGE2 (`arXiv:2202.08994`):** **EXCLUDED per `D2`** (separate dataset; adds 400 `Canon CR-2` + 400 `TOPCON TRC-NW400` images, overlapping PAPILA's camera model; permission must **not** be inferred from preprint).

### Verified Official Quotes & Licence Findings
- **Official FAQ (`https://refuge.grand-challenge.org/QandA/`, Q4 / A3 — verified verbatim `2026-12-21`):**
  > *"Q4: Can I use the dataset for my publication? ¶ A3: Yes, but you should follow the academic convention to cite this paper about the REFUGE dataset: Orlando, J. I., Fu, H., Breda, J. B., van Keer, K., Bathula, D. R., Diaz-Pinto, A., et al. (2019). REFUGE Challenge: A unified framework for evaluating automated methods for glaucoma assessment from fundus photographs[J]. Medical image analysis, 2020, 59: 101570."*
- **Official FAQ (`QandA/` Q1 / A1) & `/Rules/` (`https://refuge.grand-challenge.org/Rules/` — verified verbatim `2026-12-21`):**
  > *"Anonymous registration is NOT allowed. All information entered when registering a team, including the (TRUE) Name of the contact person, the Affiliation (including department, full name of university/institute/company, country) and the E-mail address must be COMPLETE and CORRECT. The abbreviation is not allowed. Incomplete registrations will be removed without notice. Redundant registrations will be removed without notice."*
  > *"Participating teams maintain full ownership to their algorithms and associated intellectual property they develop in course of participating in the challenge."*
- **Note on third-party mirrors:** Mirrors on Kaggle/Figshare/OpenDataLab tagging REFUGE as `CC BY 4.0` were **not** accepted as proof of licence.

### Status & Pending Human Actions
- **REFUGE1:** Official FAQ permits research publication with citation; **truthful non-anonymous registration and manual download are `PENDING`**. Inspect authenticated download-page terms, confirm public mask files across `400` training vs `800` test images, and check whether patient IDs exist.
- **REFUGE2:** **EXCLUDED (`D2`)** — do not download or use.

---

## 3. G1020

### Official Sources Checked (`2026-12-21`)
- **Official URL listed in paper (`arXiv:2006.09158`, p.1 footnote 1):** `https://www.dfki.uni-kl.de/g1020` → **HTTP `404 Not Found`** (both with and without trailing slash)
- **Alternative DFKI URL referenced in secondary literature:** `https://www.dfki.de/SDS-Info/G1020/` → **HTTP `403 Forbidden`**
- **DFKI member path tried:** `https://av.dfki.de/members/bajwa/g1020/` → **HTTP `404 Not Found`**
- **Associated paper:** `https://arxiv.org/abs/2006.09158` (Bajwa et al., *G1020: A Benchmark Retinal Fundus Image Dataset for Computer-Aided Glaucoma Detection*, IJCNN 2020)

### Paper Licence vs Dataset Licence
- **Explicit dataset licence:** **`UNKNOWN`**. Searching the full extracted text of `arXiv:2006.09158` for `licence`, `license`, `CC BY`, `terms`, `commercial`, `non-commercial`, `redistribut`, `modif` returned **zero licence declarations**.
- **Paper quotes (intent / ethics only, NOT a formal licence):**
  - P1 footnote 1: *"Available at: https://www.dfki.uni-kl.de/g1020"*
  - P2–P3: *"The records were subsequently anonymised and random unique patient identifiers were assigned to each record. Because the images are collected retrospectively and are fully anonymised the informed consent of the patients was not required."*
  - Conclusion: *"We invite research community to utilise this dataset and evaluate their segmentation and classification algorithms on it."*
  - Scale (P3): `1,020` JPG images from `432` unique patients (`1–12` images/patient; `296` glaucoma / `110` patients, `724` healthy / `322` patients; LabelMe JSON annotations verified by a veteran ophthalmologist with >25 years experience).
- **Note on mirrors:** Kaggle and Hugging Face mirrors were **not** accepted as proof of licence.

### Status & Fallback Applied (Master Plan §4)
- **Status:** **`UNAVAILABLE`** — no verified explicit dataset licence and no reachable official host (`404` / `403`). **Third-party mirrors are NOT used.**
- **Master Plan §4 fallback applied:** *"If only one of REFUGE or G1020 is usable, train on that one and record it. If neither, stop."* Accordingly, localiser and segmenter training proceeds under the **REFUGE1-only fallback** (conditional on completion of REFUGE1 user registration and download).
- **Future reopening:** G1020 may only be reconsidered if an official DFKI host and explicit written academic-use licence are obtained and approved via `docs/DECISIONS.md`.

---

## 4. Kaggle GPU Quota Documentation (`2026-12-21`)

- **Official Kaggle documentation (`https://www.kaggle.com/docs/efficient-gpu-usage`, checked via search index `2026-12-21`; SPA shell HTTP `200`):** States that Kaggle's free GPU quota resets weekly and is typically **30 hours/week** (subject to demand/resource availability; additional hours available if linked with Colab Pro/Pro+).
- **Account-level API measurement (`2026-12-21T12:57:42Z`, latest check; prior saved snapshot `env/kaggle/evidence/kaggle_quota_v2_after.json`):**
  - Prior (`2026-12-20`): `timeUsed = 1157.838491s` (`0.322 h`), remaining `20442.161509s` (`5.678 h`).
  - Latest (`2026-12-21`): `totalTimeAllowed = "21600s"` (**`6.000 h`**), `minimumTimeAllowed = "21600s"`, `timeUsed = "1355.104.0s"` (**`0.376 h`**, **`+197.27s`** since `2026-12-20`), `timeReserved = "0s"`, remaining **`20244.90s` (`5.624 h`)**, `quotaRefreshTime = "2026-12-26T00:00:00.000Z"`, `isPayToScaleEnabled = false`.
  - Session checks (read-only; no session stopped): `glaucotrust-env-setup-py312` = `COMPLETE`; `notebookd782165caf` = HTTP `404` on `GetKernelSessionStatus`.
- **Disposition:** Recorded as an **unresolved account-level discrepancy** (typical 30 h docs vs 6 h API result). **The Master Plan §6 60 GPU-hour experiment threshold is NOT altered.** Human must check Kaggle UI **Settings → Quotas** and **Active Events**.

---

## Checklist of Human Actions Required

1. **PAPILA (`10.6084/m9.figshare.14798004.v2`):** Visually confirm the rendered Figshare dataset page and any `LICENSE`/`README` file inside `PAPILA.zip` (noting UPCT portal & NLM Dataset Catalog list `GPL 3.0+` while Figshare API returns `null`, distinct from the paper's `CC BY 4.0`). Download manually into `D:\GlaucoTrust\data\raw\` only after confirmation.
2. **REFUGE1:** Complete **truthful, non-anonymous** Grand Challenge registration (no abbreviations), inspect authenticated download-page terms, download REFUGE1 manually into `D:\GlaucoTrust\data\raw\`, confirm exact mask availability (`400` training vs `800` test images), and confirm whether patient IDs exist. *(REFUGE2 stays excluded.)*
3. **G1020:** No action required for fallback (`UNAVAILABLE`, **REFUGE1-only fallback applied**). Do **not** download from Kaggle/Hugging Face mirrors.
4. **Kaggle GPU quota:** Check **Settings → Quotas** and **Active Events** (stop any idle interactive GPU session) to resolve the 30 h docs vs 6 h API discrepancy.
