# GlaucoTrust Extension Protocol — Number-Only (vCDR) Decoder Adaptation

> **Status:** `PRE-REGISTERED PROTOCOL — PRIOR-WORK CHECK COMPLETE, TRAINING NOT STARTED`  
> **Date:** `2026-12-24`  
> **Scope:** Standalone extension following the `G3: FAIL` result on PAPILA v2 (`reports/WP5.md`, `D23`). **Does NOT alter the main GlaucoTrust protocol (`docs/GlaucoTrust Master Plan.md`) or `G3` status (`FAIL`, no retry per `D4`).**

---

## 1. Motivation & Context

In WP5 (`bharadwajakshith/glaucotrust-wp5-segmenter-s0` v1, commit `925897e`), the Chákṣu v2–trained `smp.Unet` (`efficientnet-b0`) achieved strong in-domain validation (`disc_dice = 0.97621`, `cup_dice = 0.92058`), but zero-shot transfer to PAPILA v2 yielded `disc_dice_avg = 0.89932`, `cup_dice_avg = 0.50728`, `vcdr_mae_avg = 0.19105`, and `valid_rate = 0.99385`. Diagnostic inspection showed a systematic `+0.1820 / +0.1854` upward vCDR shift (`pred_mean = 0.5488` vs GT `0.3668 / 0.3634`) on `~95%` of eyes while preserving rank correlation (`r = 0.7755 / 0.7745`), consistent with a cross-dataset optic cup grading/convention shift.

**Hypothesis:** Can scalar vertical cup-to-disc ratio (`vCDR`) numbers from a small number of target-domain patients—with **no target masks**—adapt only the pretrained segmenter **decoder** so both `vCDR` error and pixel-level cup Dice improve on held-out patients?

---

## 2. Pre-Registered Method (Locked Before Any Test Score Is Seen)

- **Base checkpoint:** WP5 `segmenter.safetensors` (`SHA-256: F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020`), trained strictly on Chákṣu v2 `STAPLE` (`split_hash: 9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127`).
- **Trainable parameters:** **Decoder only** (`model.decoder` + `model.segmentation_head`); encoder weights and BatchNorm running statistics remain frozen.
- **Target supervision:** Scalar `vCDR` numbers ONLY from **`K ∈ {5, 10, 20, 50}`** target patients (both eyes of a patient included in the adaptation draw; **zero target masks**).
- **Loss function:**
  - **Target differentiable soft-vCDR loss:** smooth vertical extent ratio computed from continuous sigmoid probability maps `(p_disc, p_cup)` vs target scalar `vCDR` (with no hard thresholding during backprop).
  - **Source retention loss:** `0.5 × soft_dice + 0.5 × bce` on Chákṣu v2 training samples so masks do not collapse or distort structurally.
- **Evaluation protocol:**
  - **Patient-grouped splits, repeated draws:** for every `K ∈ {5, 10, 20, 50}`, draw `K` distinct patients repeatedly; evaluate strictly on the remaining **held-out patients** (never score any patient used to adapt).
  - Report mean and spread across repeated draws.
- **Required comparators (all using identical patient draws):**
  1. **No adaptation** (zero-shot WP5 `segmenter.safetensors` baseline).
  2. **Linear correction of the number** (`vcdr_cal = a * vcdr_pred + b` fitted on the `K` adaptation patients' scalar vCDRs only).
  3. **Cup probability threshold tuned** from the same `K` adaptation patients' scalar vCDRs only (no masks).
  4. **Fine-tuning with real target masks** on the same `K` adaptation patients (**upper bound**).
- **Pre-specified success criterion at `K = 10`:**
  - Held-out **cup Dice `>= 0.70`** (zero-shot baseline `0.50728`) **AND**
  - Held-out **vCDR MAE `<= 0.08`** (zero-shot baseline `0.19105`).
- **Reporting integrity rule:** Report the outcome verbatim either way (pass or fail). **Do NOT adjust the method, loss, hyperparameters, or threshold after seeing held-out test scores.**

---

## 3. Prior-Work Search (Closest Five Verified Papers)

Search conducted `2026-12-24` across PubMed E-utilities, arXiv API, OpenAlex, and web search. Every link below resolves to an official publisher, PubMed, or arXiv record verified during this session.

| # | Paper (Verified Metadata & Link) | Method Summary | Overlap with Proposed Extension | Difference from Proposed Extension |
|---|---|---|---|---|
| 1 | **Meng et al. (2023)**, *Dual Consistency Enabled Weakly and Semi-Supervised Optic Disc and Cup Segmentation With Dual Adaptive Graph Convolutional Networks*, **IEEE TMI** 42(2):416–429. DOI: [`10.1109/TMI.2022.3203318`](https://doi.org/10.1109/TMI.2022.3203318) · PMID: [`36044486`](https://pubmed.ncbi.nlm.nih.gov/36044486/) · Code: [`GitHub`](https://github.com/smallmax00/Dual_Adaptive_Graph_Reasoning) | Proposes DAGCN with PM/mSDF/B-ROI dual consistency and a **differentiable vCDR estimating layer** so scalar **vCDR acts as weak supervision** for OD/OC segmentation. | **HIGH (loss mechanism):** Directly uses differentiable vCDR loss from scalar vCDR values for OD/OC segmentation without extra masks. | Abstract describes weakly/semi-supervised graph-network training rather than few-shot (`K=5/10/20/50`) decoder-only cross-domain adaptation with source retention + linear/threshold comparators. *(Note: OA PDF timed out; full PDF body NOT read.)* |
| 2 | **Meng et al. (2024)**, *Multi-granularity learning of explicit geometric constraint and contrast for label-efficient medical image segmentation and differentiable clinical function assessment*, **Medical Image Analysis** 95:103183. DOI: [`10.1016/j.media.2024.103183`](https://doi.org/10.1016/j.media.2024.103183) · PMID: [`38692098`](https://pubmed.ncbi.nlm.nih.gov/38692098/) | Hybrid framework combining polygon vertices (`PolyV`), pixel masks (`PixelR`), boundary contrastive loss, and **differentiable clinical function assessment (vCDR, LVEF)** as auxiliary weak supervision. | **HIGH (loss mechanism):** Uses differentiable vCDR supervision from clinical numbers alongside segmentation. | Multi-granularity semi-supervised training requiring `PolyV`/`PixelR` supervision, not target-mask-free decoder-only adaptation. *(Note: paywalled; abstract verified, full PDF NOT read.)* |
| 3 | **Bateson et al. (2021)**, *Constrained Domain Adaptation for Image Segmentation*, **IEEE TMI** 40(7):1875–1887 (earlier MICCAI 2019). DOI: [`10.1109/TMI.2021.3067688`](https://doi.org/10.1109/TMI.2021.3067688) · arXiv: [`1908.02996`](https://arxiv.org/abs/1908.02996) | Unsupervised domain adaptation embedding differentiable global inequality constraints on target outputs (structure size/shape priors estimated from source). | **MEDIUM (adaptation mechanism):** Cross-domain segmentation adaptation using differentiable scalar geometric constraints without target masks. | Uses source-estimated size/shape priors on unlabeled target images, not measured target-patient vCDR labels or decoder-only adaptation. |
| 4 | **Bateson et al. (2020 / 2022)**, *Source-Relaxed Domain Adaptation for Image Segmentation*, **MICCAI 2020**. DOI: [`10.1007/978-3-030-59710-8_48`](https://doi.org/10.1007/978-3-030-59710-8_48) · arXiv: [`2005.03697`](https://arxiv.org/abs/2005.03697) (extended source-free journal version: arXiv [`2108.03152`](https://arxiv.org/abs/2108.03152)) | AdaMI: minimizes target entropy regularized by KL divergence to a domain-invariant class-ratio prior, with no source images at adaptation time. | **MEDIUM (ratio prior):** Adapts segmentation using a scalar anatomical ratio prior with no target masks. | Source-free (no source retention loss), unsupervised (no target-patient measured ratio), evaluated on spine MRI rather than OD/OC. |
| 5 | **Kervadec et al. (2019)**, *Constrained-CNN losses for weakly supervised segmentation*, **Medical Image Analysis** 54:88–99. DOI: [`10.1016/j.media.2019.02.009`](https://doi.org/10.1016/j.media.2019.02.009) · arXiv: [`1805.04628`](https://arxiv.org/abs/1805.04628) | Foundational differentiable penalty loss imposing global inequality constraints (e.g., region size) directly on CNN softmax outputs without dense masks. | **MEDIUM (loss foundation):** Establishes differentiable scalar-constraint penalties for weakly supervised segmentation. | General weakly supervised CNN training; not cross-domain decoder-only adaptation, not OD/OC vCDR, and no linear/threshold comparators. |

*(Additional OD/OC domain-adaptation reference verified for context: **Zhang et al. 2022**, SCUDA, *Sensors* 22(22):8748, DOI [`10.3390/s22228748`](https://doi.org/10.3390/s22228748), PMID [`36433345`](https://pubmed.ncbi.nlm.nih.gov/36433345/) — unsupervised OD/OC domain adaptation with source-derived shape-constraint loss, no target vCDR supervision.)*

### Prior-Work Determination & Training Gate
- **Exact match found?** **No verified paper** combines all elements of this extension: few-shot (`K ∈ {5, 10, 20, 50}`) **decoder-only** cross-domain adaptation of a frozen source U-Net using **only** target scalar vCDRs (zero target masks) + differentiable soft-vCDR loss + source-data retention loss, benchmarked against linear vCDR correction, cup threshold tuning, and real-mask fine-tuning.
- **Important disclosure / no novelty claim:** Differentiable vCDR supervision **already exists** in **Meng et al. (2023)** and **Meng et al. (2024)**, and differentiable scalar-constraint penalties / domain-adaptation priors **already exist** in **Kervadec et al. (2019)** and **Bateson et al. (2020, 2021)**. Because the full PDF bodies of Meng et al. (2023, 2024) could not be opened (Liverpool repository timeout / Elsevier paywall), **extension training is HELD** pending human review of this prior-work overlap (per instruction: *"If one already does this, stop before training."*).
