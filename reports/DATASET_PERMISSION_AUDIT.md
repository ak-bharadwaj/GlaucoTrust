# GlaucoTrust — Dataset Permission Audit

- **Date checked:** `2026-12-21`
- **Workspace:** `D:\GlaucoTrust`
- **Scope:** Official source and licence investigation only. No accounts registered, no terms accepted, no datasets or patient images downloaded, and no third-party mirrors (Kaggle, Hugging Face, GitHub re-uploads, etc.) accepted as proof of licence.
- **Overall approval status:** **NONE APPROVED** — all three datasets require explicit human confirmation on the official dataset page (or written permission from the data provider) before download or use.

---

## Summary Table

| Dataset | Official Repository / Host | Associated Paper Licence | Dataset Licence Established? | Academic Research Permission | Redistribution / Modification | Registration / Access | Status |
|---|---|---|---|---|---|---|---|
| **PAPILA** | Figshare `https://figshare.com/articles/dataset/PAPILA/14798004` (`10.6084/m9.figshare.14798004.v1` / `.v2`) | **CC BY 4.0** (*Sci Data* `10.1038/s41597-022-01388-1` & 2024 correction) | **CONFLICTING / UNVERIFIED** (API returns `null`; search snippets of Figshare/UM portal cite `GPL 3.0+`) | Intended for scientific/research use per paper *Usage Notes*, **not yet legally confirmed via explicit dataset licence** | **UNKNOWN** until exact dataset licence on Figshare HTML / archive LICENSE file is verified | Public listing (590,857,635 B `PAPILA.zip` in API metadata); HTML page returned HTTP `202` empty body to script | **HUMAN CONFIRMATION REQUIRED** |
| **REFUGE (1 / 2018)** | `https://refuge.grand-challenge.org/` (MICCAI 2018) | ArXiv preprint (`1910.03667`) / *MedIA* 2020 (article terms, distinct from data) | **UNKNOWN** (no explicit licence string found in `1910.03667` or public `/Rules/` page) | Challenge `/Rules/` covers participation, not a standalone dataset licence | **UNKNOWN** (challenge rules cover submitted algorithms' IP, not dataset redistribution) | Grand Challenge account registration required (`Anonymous registration is NOT allowed`); `/Download/` returned HTTP `403` | **UNKNOWN — HUMAN CONFIRMATION REQUIRED** |
| **REFUGE2 (2020)** | `https://refuge.grand-challenge.org/` (MICCAI 2020 / OMIA7) | Preprint (`arXiv:2202.08994`) | **CC BY-NC-ND** *(stated in REFUGE2 preprint; download page itself returned HTTP `403` so page text unverified)* | Permitted for non-commercial research per preprint statement — **verify on download page** | **NoDerivs (`-ND`) & NonCommercial (`-NC`)** per preprint; restricts redistributing modified data | Grand Challenge account registration required; `/REFUGE2Download/` returned HTTP `403` | **PARTIALLY CITED — HUMAN CONFIRMATION REQUIRED** |
| **G1020** | Paper cites `https://www.dfki.uni-kl.de/g1020` (HTTP **`404`** on `2026-12-21`) | IEEE IJCNN 2020 / arXiv `2006.09158` (paper terms, distinct from data) | **UNKNOWN** (no licence stated in paper; official host URLs unreachable: `404` / `403`) | Paper invites *"research community to utilise this dataset"* — **not a formal licence** | **UNKNOWN** | Official URL `404`; `dfki.de/SDS-Info/G1020/` returned `403` | **UNKNOWN — HUMAN CONFIRMATION REQUIRED** |

---

## 1. PAPILA

### Official Sources Checked (`2026-12-21`)
- **Official dataset page (cited in paper):** `https://figshare.com/articles/dataset/PAPILA/14798004` (HTML fetch returned HTTP `202` empty body to automated client — anti-bot/JS gate; not bypassed)
- **Official Figshare REST API v2 (metadata only, no file download):**
  - `https://api.figshare.com/v2/articles/14798004` (v2, DOI `10.6084/m9.figshare.14798004.v2`, modified `2022-05-31T12:54:23Z`)
  - `https://api.figshare.com/v2/articles/14798004/versions/1` (v1, DOI `10.6084/m9.figshare.14798004.v1`, published `2022-04-29T09:26:31Z`)
- **Official paper XML (NCBI E-utilities):** `https://pmc.ncbi.nlm.nih.gov/articles/PMC9184612/` (*Scientific Data* **9**, 291, 2022, DOI `10.1038/s41597-022-01388-1`)
- **2024 Author Correction XML (NCBI E-utilities):** `https://pmc.ncbi.nlm.nih.gov/articles/PMC11024128/` (*Scientific Data* **11**, 391, 17 April 2024, DOI `10.1038/s41597-024-03175-6`)
- **UM portal link (from Master Plan Sources):** `https://portalinvestigacion.um.es/documentos/668fc47cb9e7c03b01bdee0a` (direct TLS request failed: *"An unexpected error occurred on a send"*)

### Paper Licence vs Dataset Licence
- **Research paper licence (verified in PMC9184612 & PMC11024128 XML):** **CC BY 4.0**
  > *"© The Author(s) 2022, corrected publication 2024 ... Open Access This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons license, and indicate if changes were made."*
  - This explicitly covers **the article** (and third-party material included in the article), **not** automatically the external Figshare zip archive (`PAPILA.zip`, 590,857,635 B).
- **Dataset licence (verified conflict):**
  - Official **Figshare REST API v2** returns **null** on both version 1 and version 2:
    ```json
    "license": {
      "value": null,
      "name": null,
      "url": null
    }
    ```
  - Figshare API `description` mentions no licence name; it says:
    > *"Please cite the article and not the figshare repository."*
  - Search-indexed metadata of `figshare.com` and Master Plan's reference to `portalinvestigacion.um.es` indicate **`GPL 3.0+`** (GNU General Public License v3.0 or later), **which is a copyleft software licence rather than a standard data licence** and contradicts a `null` API field. Note: we did **not** use Kaggle or third-party mirrors as proof.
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
- **Official challenge home:** `https://refuge.grand-challenge.org/` (HTTP `200`, redirects to REFUGE program / OMIA7 page)
- **Official rules page:** `https://refuge.grand-challenge.org/Rules/` (HTTP `200`)
- **Download pages:**
  - `https://refuge.grand-challenge.org/Download/` → HTTP **`403 Forbidden`** (requires login / access check)
  - `https://refuge.grand-challenge.org/REFUGE2Download/` → HTTP **`403 Forbidden`**
  - `https://refuge.grand-challenge.org/REFUGE2Details/` → HTTP **`403 Forbidden`**
- **Associated papers (text metadata only, no datasets downloaded):**
  - REFUGE1: `https://arxiv.org/abs/1910.03667` (Orlando et al., *Medical Image Analysis* 59, 101570, 2020)
  - REFUGE2: `https://arxiv.org/abs/2202.08994` (Fang et al., *REFUGE2 Challenge*, 2022)

### Important Release Distinction (Master Plan Ambiguity)
- **REFUGE1 (`arXiv:1910.03667`, Master Plan Source):** 1,200 CFPs = 400 training (`Zeiss Visucam 500`, `2124×2056`) + 400 offline test + 400 online test (`Canon CR-2`, `1634×1634`). Note: **no public licence string** was found in the REFUGE1 paper text or on `/Rules/`.
- **REFUGE2 (`arXiv:2202.08994`):** 2,000 CFPs (extends REFUGE1 with 400 extra `Canon CR-2` + **400 `TOPCON TRC-NW400`** images at `1848×1848` — **note: same camera model as PAPILA!**).

### Paper Quotes & Licence Findings
- **Public `/Rules/` page (`https://refuge.grand-challenge.org/Rules/`):** Contains *Terms of Participation* only (not a dataset licence):
  > *"The following ''Terms of Participation'' apply to those who register a team and download the data. Registration ¶ Anonymous registration is NOT allowed. All information entered when registering a team, including the ( TRUE ) Name of the contact person, the Affiliation (including department, university/institute/company, country) and the E-mail address must be COMPLETE and CORRECT."*
  > *"Participating teams maintain full ownership to their algorithms and associated intellectual property they develop in course of participating in the challenge."*
  > *"When publishing the obtained results in scientific publications, you should make an appropriate citation in accordance with academic custom."*
- **REFUGE2 preprint (`arXiv:2202.08994`, Section 2.2):**
  > *"The dataset is publicly available through the download page of the challenge website and is permitted to be used under the CC BY-NC-ND(Attribution-NonCommercial-NoDerivs) license."*
- **REFUGE1 paper (`arXiv:1910.03667`):** Describes the dataset as *"publicly released"* and notes that labels are public for training and offline test sets (online test ground truth kept private for challenge evaluation); **does NOT state a CC/GPL/custom licence** in the inspected text.
- **Note on third-party mirrors:** Mirrors on Kaggle/Figshare/OpenDataLab tagging REFUGE as `CC BY 4.0` were **not** accepted as proof of licence because they conflict with REFUGE2's preprint statement (`CC BY-NC-ND`) and lack official verification from Zhongshan Ophthalmic Center / Grand Challenge.

### Permissions, Restrictions & Human Confirmation Needed
- **REFUGE1 dataset licence:** **`UNKNOWN`** (must inspect authenticated download page).
- **REFUGE2 dataset licence:** Stated as **`CC BY-NC-ND`** in preprint, **pending verification on actual download page**:
  - **Academic / non-commercial research:** Permitted under `-NC` (NonCommercial), subject to any Grand Challenge click-through terms.
  - **Redistribution & modification:** **`-ND` (NoDerivs)** forbids distributing modified/transformed versions of the dataset (crops, derived masks). Internal research training use is separate from redistributing derivatives — never commit raw or derived REFUGE images/masks to Git or public repos.
  - **Commercial deployment:** Prohibited under `-NC` without explicit permission from Zhongshan Ophthalmic Center / organizers.
- **Registration & access:** Requires a **non-anonymous Grand Challenge account** with true name, affiliation, and email. (Agent must **not** register or accept terms per Rule 8.)
- **Explicit human confirmation required:** Specify whether **REFUGE1** or **REFUGE2** is intended, log into Grand Challenge personally, inspect the exact licence/terms shown on the download page, and confirm which subsets include public OD/OC masks (and whether **student/patient IDs** exist — none are described in REFUGE1 Table 2!).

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

### Permissions, Restrictions & Human Confirmation Needed
- **Academic research permission:** Paper expresses intent for research-community use, **but no formal licence text or reachable official download page could be verified**.
- **Redistribution & modification:** **`UNKNOWN`**.
- **Registration & access:** Official DFKI URL is currently `404` / `403`. Human must locate any moved official DFKI host or contact the DFKI Augmented Vision / Smart Data and Knowledge Services authors directly to confirm (a) an official authorized download link and (b) explicit written academic-use licence/terms.
- **Master Plan §4 fallback reminder:** *"If only one of REFUGE or G1020 is usable, train on that one and record it. If neither, stop."*

---

## Checklist of Human Actions Required

1. **PAPILA:** Open `https://figshare.com/articles/dataset/PAPILA/14798004` (and `portalinvestigacion.um.es` if accessible) in a browser; capture the exact rendered licence text (resolving API `null` vs `GPL 3.0+` listing) and confirm v1 vs v2. If academic use is disallowed, **stop and re-scope** (§4).
2. **REFUGE:** Decide **REFUGE1 vs REFUGE2**; register/sign in on `refuge.grand-challenge.org` personally (never anonymous); inspect and record the exact download-page licence terms (confirming whether `CC BY-NC-ND` applies to REFUGE1 as well as REFUGE2) and confirm whether patient IDs exist.
3. **G1020:** Locate the current official DFKI host or email the DFKI authors for official access and licence terms. Do **not** rely on Kaggle/Hugging Face mirrors for licence proof. If unavailable or terms cannot be confirmed, invoke §4 fallback (train on REFUGE only, record in `docs/DECISIONS.md`).
4. **Record confirmation in writing** (with dates, exact licence quotes, and dataset versions) before downloading any dataset into `D:\GlaucoTrust\data\raw\`.
