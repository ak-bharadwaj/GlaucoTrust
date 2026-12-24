# GlaucoTrust Extension Protocol — Post-Hoc Number-Only (vCDR) Adaptation

> **Status:** `FROZEN PRE-REGISTERED EXTENSION (APPROVED TO RUN — POST-HOC, PAPILA-INFORMED)`  
> **Date:** `2026-12-24`  
> **Main-study separation:** **All original GlaucoTrust results and `G3 = FAIL` (`reports/WP5.md`, `D23`) remain completely unchanged.** This extension is explicitly disclosed as **post-hoc and PAPILA-informed** and makes **NO novel-algorithm claim**.

---

## 1. Research Question

> *How many scalar `vCDR` values from a new clinical site are needed to make a Chákṣu-trained optic disc/cup segmenter usable?*

Motivation: Zero-shot transfer of the Chákṣu v2–trained `smp.Unet` (`efficientnet-b0`, `segmenter.safetensors` SHA-256 `F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020`) to PAPILA v2 produced `disc_dice_avg = 0.89932`, `cup_dice_avg = 0.50728`, `vcdr_mae_avg = 0.19105`, and `valid_rate = 0.99385` (`G3: FAIL`, no retry per `D4`). Diagnostic inspection showed a systematic `+0.1820 / +0.1854` upward vCDR bias (`pred_mean = 0.5488` vs GT `0.3668 / 0.3634`) while maintaining Pearson `r = 0.7755 / 0.7745`.

---

## 2. Frozen Experimental Protocol

- **Base checkpoint:** WP5 `segmenter.safetensors` (`F649AC30...`), trained strictly on Chákṣu v2 `STAPLE` (`split_hash: 9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127`).
- **Crop source:** Fixed G1-approved localiser (`localizer_d21.safetensors`, SHA-256 `36A5C493...`). The `3` unlocalised PAPILA eyes (`RET055OD`, `RET093OD`, `RET268OD`) remain tracked in all denominators per `D11 §C` (not silently dropped; adaptation draws select only from patients with valid localised eyes, while held-out evaluation reports both all-held-out-eye metrics and valid-eye vCDR MAE explicitly).
- **Target `vCDR` reference:** Mean of `exp1` and `exp2` GT `vCDR` for adaptation supervision (representing a single site grader's scalar measurement, zero masks); held-out evaluation reports against **`exp1`**, **`exp2`**, and their **average** separately.
- **Sample sizes (number of adaptation patients):** **`K ∈ {0, 5, 10, 20, 50}`**.
- **Splitting & leakage rule:** **Patient-grouped draws** (both eyes of any sampled patient move together into either the adaptation set or the held-out evaluation set). **NEVER score a patient used to adapt** (`assert adapt_patients.isdisjoint(eval_patients)` inside every draw).
- **Repeated draws:** **`500` deterministic draws** (fixed master seed `20261224`) for `offset`, `linear`, `cup_threshold`, and `number_only_decoder` (unless GPU wall-clock runtime requires documenting an exact batched execution limit, reported transparently without altering the protocol); **`20` draws** (first `20` of the exact same `500` patient draws) for `mask_finetune` (upper bound).
- **Arms (all evaluated on identical held-out patient sets per draw):**
  1. **No adaptation (`K = 0`):** Zero-shot WP5 `segmenter.safetensors` predictions (`threshold = 0.5`).
  2. **Offset calibration (CPU):** Fit scalar shift `b = mean(y_true - vcdr_pred)` on the `K` adaptation patients; predict `clip(vcdr_pred + b, 0, 1)`. *(Scalar output only; cup mask & Dice unchanged at zero-shot baseline.)*
  3. **Linear calibration (CPU):** Fit OLS `vcdr_cal = clip(a * vcdr_pred + b, 0, 1)` on the `K` adaptation patients (falls back to offset when `var(vcdr_pred) < 1e-8`). *(Scalar output only; cup mask & Dice unchanged.)*
  4. **Cup threshold tuning (CPU on cached prob maps):** Search single global cup probability threshold `tau ∈ [0.05, 0.99]` (grid step `0.01`) minimizing MAE against the `K` adaptation patients' scalar `vCDR` values (**zero target masks**). Evaluates both held-out `vCDR MAE`, **cup Dice**, and glaucoma-vs-healthy AUC.
  5. **Number-only decoder tuning (GPU):** Freeze `model.encoder` (weights & BatchNorm stats fixed); fine-tune **`model.decoder` + `model.segmentation_head`** only using:
     - **Target loss (zero masks):** Differentiable soft-`vCDR` L1 loss between smooth vertical span ratio of predicted continuous sigmoid `(p_disc, p_cup)` maps and the `K` adaptation patients' scalar `vCDR` values, inspired by **Bateson et al. (2020, 2021)** constrained adaptation and **Meng et al. (2023, 2024)** differentiable `vCDR` weak supervision.
     - **Source retention loss:** `0.5 × soft_dice(eps=1e-6) + 0.5 × bce` on Chákṣu v2 training batches so predicted masks do not collapse or distort structurally.
  6. **Mask fine-tuning upper bound (GPU, `20` draws):** Same frozen encoder / trainable decoder + seg head, fine-tuned with **real target disc + cup masks** (`exp1`/`exp2` average soft targets or both) + source retention loss on the first `20` patient draws per `K`.
- **Pre-specified success criterion:** **`vCDR MAE <= 0.10` in `>= 97.5%` of draws** (evaluated at each `K` against mean of `exp1`/`exp2`, and reported per expert).
- **Required reported metrics (every arm, every `K`):**
  - Held-out `vCDR MAE` (mean, median, p95, p97.5, `% draws <= 0.10`)
  - Held-out **cup Dice** (and disc Dice, valid rate) for mask-producing arms (`K=0`, `cup_threshold`, `number_only_decoder`, `mask_finetune`)
  - Held-out **glaucoma-vs-healthy ROC AUC** (excluding `suspect` class `2`, computed using each eye's predicted/calibrated `vCDR` score)
- **Reporting integrity rule:** Do **NOT** modify the method, loss weights, learning rate, threshold grid, or success threshold after seeing held-out test scores. Report positive, neutral, or negative outcomes verbatim.

---

## 3. Prior-Work Check & Explicit Credits (No Novel-Algorithm Claim)

Search verified `2026-12-24` across PubMed E-utilities, arXiv API, OpenAlex, and web search. **No novelty claim is made** for differentiable `vCDR` supervision or scalar-constrained domain adaptation.

| # | Paper (Verified Metadata & Link) | Relevance & Credit |
|---|---|---|
| 1 | **Meng et al. (2023)**, *Dual Consistency Enabled Weakly and Semi-Supervised Optic Disc and Cup Segmentation With Dual Adaptive Graph Convolutional Networks*, **IEEE TMI** 42(2):416–429. DOI: [`10.1109/TMI.2022.3203318`](https://doi.org/10.1109/TMI.2022.3203318) · PMID: [`36044486`](https://pubmed.ncbi.nlm.nih.gov/36044486/) · [GitHub](https://github.com/smallmax00/Dual_Adaptive_Graph_Reasoning) | Credits the **differentiable `vCDR` estimating layer** and scalar `vCDR` weak supervision for OD/OC segmentation. *(Abstract & README verified; OA PDF timed out.)* |
| 2 | **Meng et al. (2024)**, *Multi-granularity learning of explicit geometric constraint and contrast for label-efficient medical image segmentation and differentiable clinical function assessment*, **Medical Image Analysis** 95:103183. DOI: [`10.1016/j.media.2024.103183`](https://doi.org/10.1016/j.media.2024.103183) · PMID: [`38692098`](https://pubmed.ncbi.nlm.nih.gov/38692098/) | Extends differentiable clinical function supervision (`vCDR`, `LVEF`) in a multi-granularity semi-supervised framework. *(Abstract verified; paywalled.)* |
| 3 | **Bateson et al. (2021)**, *Constrained Domain Adaptation for Image Segmentation*, **IEEE TMI** 40(7):1875–1887 (MICCAI 2019). DOI: [`10.1109/TMI.2021.3067688`](https://doi.org/10.1109/TMI.2021.3067688) · arXiv: [`1908.02996`](https://arxiv.org/abs/1908.02996) | Credits **constrained domain adaptation** via differentiable scalar geometric inequality penalties without target masks. |
| 4 | **Bateson et al. (2020/2022)**, *Source-Relaxed Domain Adaptation for Image Segmentation*, **MICCAI 2020**. DOI: [`10.1007/978-3-030-59710-8_48`](https://doi.org/10.1007/978-3-030-59710-8_48) · arXiv: [`2005.03697`](https://arxiv.org/abs/2005.03697) (extended source-free: [`2108.03152`](https://arxiv.org/abs/2108.03152)) | Credits ratio-prior regularization for source-relaxed/source-free segmentation adaptation (AdaMI). |
| 5 | **Kervadec et al. (2019)**, *Constrained-CNN losses for weakly supervised segmentation*, **Medical Image Analysis** 54:88–99. DOI: [`10.1016/j.media.2019.02.009`](https://doi.org/10.1016/j.media.2019.02.009) · arXiv: [`1805.04628`](https://arxiv.org/abs/1805.04628) | Foundational differentiable penalty loss for scalar size constraints under weak supervision. |

*(Additional context: **Zhang et al. 2022**, SCUDA, *Sensors* 22(22):8748, DOI [`10.3390/s22228748`](https://doi.org/10.3390/s22228748), PMID [`36433345`](https://pubmed.ncbi.nlm.nih.gov/36433345/).)*

---

## 4. Second-Site Generalisation Check (Drishti-GS & `RIM-ONE DL` Excluded)

- **Drishti-GS (`EXCLUDED — unreachable`):**
  - Checked twice (`2026-12-24`, including one explicit retry): `http://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Home.php` and `https://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Home.php` both failed DNS resolution (`Errno 11001: getaddrinfo failed`). Third-party Kaggle mirrors are rejected as proof of licence. **Left out permanently.**
- **`RIM-ONE DL` (`EXCLUDED — README forbids cross-database training/tuning`):**
  - Checked official repository [`https://github.com/miag-ull/rim-one-dl`](https://github.com/miag-ull/rim-one-dl) (`2026-12-24`, HTTP `200`, no `LICENSE` file). Its README explicitly states:
    > *"Moreover, **use only the data included in RIM-ONE DL**, do not add more images from different databases to train your model or tune your algorithm."*
  - **Do NOT download or use `RIM-ONE DL`.**

---

## 5. Additional Target Sites — Camera Hold-Outs Within Chákṣu v2 (`CC BY 4.0`)

Because Drishti-GS is unreachable and `RIM-ONE DL` forbids combining databases, two leave-one-camera-out sites inside **Chákṣu v2** (`10.6084/m9.figshare.20123135.v2`, `CC BY 4.0`, `D20`) test the exact same frozen protocol:

- **Hold-out (a) — Target `Bosch` (`145` images):**
  - Base segmenter trained strictly on **`Remidio + Forus`** (`1,074 + 126 = 1,200` images, 85/15 train/val split stratified by camera, `seed = 42`). **Zero `Bosch` images train, validate, or select checkpoints.**
- **Hold-out (b) — Target `Forus` (`126` images):**
  - Base segmenter trained strictly on **`Remidio + Bosch`** (`1,074 + 145 = 1,219` images, 85/15 train/val split stratified by camera, `seed = 42`, known `Bosch` `P<n>` pairs grouped in the same split). **Zero `Forus` images train, validate, or select checkpoints.**
- **Exact protocol parity with PAPILA extension (§2):**
  - Same architecture (`smp.Unet`, `efficientnet-b0`, `imagenet`), loss (`0.5 × soft_dice(eps=1e-6) + 0.5 × bce`), optimizer/hyperparams (`lr = 3e-4`, `wd = 1e-4`, `bs = 8`, `max_epochs = 100`, `patience = 15`, `seed = 42`), `K ∈ {0, 5, 10, 20, 50}`, same arms (`no_adaptation`, `offset`, `linear`, `cup_threshold`, `number_only_decoder`, `mask_finetune` `20` draws), and same success rule (`vCDR MAE <= 0.10` in `>= 97.5%` of draws), using **`STAPLE` `vCDR`** as target reference.
  - **Unit of sampling disclosure:** Where patient IDs are unavailable in Chákṣu filenames (`Forus`, and non-`P*` `Bosch` images), **`K` counts images** (known `Bosch` `P<n>` image pairs are grouped together so no patient leaks between adapt and eval).
  - **Required zero-shot bias report:** Report exact zero-shot bias (`mean(pred_vcdr - gt_vcdr)` and median bias) with **no adaptation (`K = 0`)** for both `Bosch` and `Forus`.
  - **Diagnosis AUC note:** Chákṣu `STAPLE` bundle contains no diagnosis labels; report `glaucoma_vs_healthy_auc = N/A (no labels in bundle)` rather than inferring labels.

---

## 6. GPU Execution Priority Order

1. **Priority 1:** Finish **`WP4`** (`s22`, `s33`), run `scripts/evaluate_outer.py` once, and check **`G2`**.
2. **Priority 2:** Run **`PAPILA` GPU extension arms** (`glaucotrust-ext-vcdr-gpu`).
3. **Priority 3:** Run the **two Chákṣu camera hold-out trainings & extension evaluations** (`(a)` target `Bosch`, `(b)` target `Forus`).
*(Main-study `WP6` TTA anatomy, `WP8` R2/Grad-CAM, and `WP9` all-PAPILA `B1` demo refit execute cleanly around Priority 1–2 slots without violating the priority above.)*
