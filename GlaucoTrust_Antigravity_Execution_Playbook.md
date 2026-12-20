# GlaucoTrust — Strict Antigravity Execution Playbook

**Purpose:** Convert `docs/GlaucoTrust Master Plan.md` into a controlled, sequential implementation workflow for Antigravity.

**Authority:** The Master Plan dated 03 December 2026 is the sole technical and research authority. This playbook is an execution aid only. It does not replace, amend, reinterpret, or relax the Master Plan. If this playbook and the Master Plan differ, stop and follow the Master Plan while asking the human to resolve the discrepancy.

**Current execution rule:** Execute **WP0 only** until the human explicitly approves G0. Do not start WP1, WP2, or any later work package automatically.

---

## 1. Roles and responsibilities

- **Human team:** dataset terms and permissions, manual downloads where required, GPU availability, guide sign-off, and written approval at gates.
- **Antigravity:** repository inspection, implementation, tests, controlled runs, raw outputs, and work-package reports.
- **Independent reviewer / ChatGPT review:** inspect the evidence and challenge methodology, leakage controls, code, tests, and reported metrics. This review does not replace human gate approval.
- **Human project owner:** decides whether to approve the next stage. Silence is not approval.

## 2. Non-negotiable execution rules

Antigravity must obey all of the following throughout the project:

1. Work on **one work package at a time**, in this order: WP0 → G0 → WP1 → WP2 → WP3 → G1 → WP4 → G2 → WP5 → G3 → WP6 → WP7 → G4 → WP8 → WP9.
2. At every gate, stop. Do not continue until the human gives explicit written approval.
3. Do not interpret a planned date as permission to skip a work package or gate. If dates have slipped, report the delay as a deviation; do not silently rewrite the schedule.
4. Every reported number must come from a committed script and cite its run ID and output file. Preserve raw, unedited command output.
5. Never edit tests, thresholds, splits, hashes, label mappings, or evaluation rules merely to make a check pass.
6. PAPILA images and masks must never train or tune the localiser or segmenter.
7. Outer-test folds may be scored only by `scripts/evaluate_outer.py`. That script must append time, commit, config hash, and reason to `reports/test_ledger.csv`. Never delete or rewrite ledger rows.
8. Never place stub, synthetic, illustrative, or placeholder results in `reports/`. Synthetic fixtures may be used in tests where specified; they are not experimental results.
9. Never put datasets, patient images, or model checkpoints in Git or CI.
10. Never accept dataset terms, register accounts, or download gated data on the human's behalf. Ask the human to perform and confirm those actions.
11. If a required detail, contradiction, permission, dataset, resource, or acceptance decision is missing and the Master Plan provides no fallback, stop and ask. Do not guess.
12. Changes to the Master Plan require human approval and an entry in `docs/DECISIONS.md`.
13. Do not implement items explicitly marked “Not built” unless the human formally approves a plan change: ViT, ResNet50, deep ensemble, MC dropout, distribution embedding, external classification test, patient records, and public deployment.
14. The application is a research prototype, not a clinical diagnostic device. Do not describe its output as a diagnosis or make clinical-performance claims unsupported by the evaluation.
15. Do not claim a task is complete because code was written. Completion requires the relevant tests, command output, evidence files, and work-package report.

## 3. Required working method for every work package

For each work package, Antigravity must use this sequence:

### A. Preflight
- Confirm the active repository path and the exact Master Plan path.
- Read the relevant Master Plan sections before acting.
- Inspect `git status`, current branch, latest commit, existing files, and existing reports.
- Do not overwrite, delete, reset, or clean existing user work.
- Identify prerequisites and human actions.
- List ambiguities, contradictions, missing information, and risks before implementation.

### B. Task breakdown
- Present a numbered list of small tasks for this work package.
- For each task, state: files to create/change, intended behaviour, tests, required inputs, and evidence to produce.
- Map each task to the Master Plan section and the work package pass criteria.
- Do not invent new scientific thresholds or acceptance criteria.
- Wait for human approval if the preflight reveals a blocker, unresolved contradiction, or human decision.

### C. Controlled implementation
- Implement only the approved work package.
- Keep changes small and reviewable.
- Add tests with the implementation; do not defer all testing to the end.
- Run the exact check command specified by the Master Plan, plus relevant targeted tests and Ruff where applicable.
- Do not launch expensive training or evaluation runs until prerequisites, compute budget, and required approval are confirmed.
- Preserve raw logs and outputs. Do not hand-edit metric outputs.

### D. Verification
- Run the work package's specified pass check.
- Inspect the outputs rather than relying only on exit codes.
- Check for data leakage, test weakening, changed thresholds, accidental data/checkpoint commits, and unintended scope expansion.
- If anything fails, report the failure and evidence. Do not bypass the check.
- If a retry is explicitly allowed by the Master Plan, disclose exactly what changed and why. If retry permission conflicts with another rule, stop for human clarification.

### E. Work-package report
Create `reports/WPn.md` using the exact report headings from Master Plan section 11:

```text
WP / commit:
Files changed:
Commands run and raw unedited output (tail):
Each pass criterion: PASS / FAIL with evidence file
Run IDs and config hashes:
Deviations:
Not done / problems:
Questions for the human:
```

The report must distinguish **PASS**, **FAIL**, **BLOCKED**, and **NOT RUN**. Never label a blocked or unrun item as passed. Include paths to logs, test output, manifests, hashes, and artifacts. Do not paste invented run IDs or hashes.

### F. Stop
- Stop after the work-package report.
- State whether the associated gate is ready for review.
- Do not start the next WP, even if it appears straightforward.
- Wait for explicit written human approval.

---

## 4. Ordered project breakdown

The task lists below are implementation subdivisions, not new technical requirements. The Master Plan's own thresholds, metrics, data rules, architecture, and pass criteria remain authoritative.

## WP0 — Research and data audit; compute benchmark

**Master Plan sections:** 2, 4, 6, 9, 11, 12.  
**Required check:** `python scripts/audit.py`  
**Pass criteria:** 244 patients and 488 eyes reconciled; dataset terms confirmed by the human; compute rule applied.  
**Human gate:** G0.

### WP0 tasks

1. **Repository and environment inventory**
   - Inspect the existing workspace without deleting or restructuring user files.
   - Record Python/runtime and available compute hardware. The plan assumes one GPU with at least 8 GB; confirm actual availability with the human.
   - Identify whether datasets are already present and whether each source is gated. Do not download anything or accept terms.

2. **Dataset and permission audit**
   - Confirm the intended dataset roles: PAPILA is the only classification set; REFUGE and G1020 are for localiser and segmenter training.
   - Identify which datasets are available, their versions, locations, and access/permission status.
   - For PAPILA, explicitly flag the licence discrepancy in the plan: the paper is listed as CC BY 4.0 while a university portal lists GPL 3.0+. The human must confirm the applicable terms on the dataset page.
   - Do not proceed with restricted data until the human confirms permission and completes any required download.

3. **PAPILA count and label audit**
   - Verify the expected 244 patients and 488 eyes from the actual files, not from an assumed count.
   - Verify raw label codes against the dataset files and the 2024 correction: raw code `0 = healthy`, `1 = glaucoma`, `2 = suspect`.
   - Preserve `label_raw`; do not overwrite source labels. Record the mapping separately and document evidence.
   - Do not use clinical fields as model inputs and do not create classes from other datasets.

4. **Integrity and duplicate audit**
   - Plan/implement the audit needed to calculate file SHA-256 and 64-bit perceptual hashes.
   - Flag perceptual-hash pairs with Hamming distance ≤ 6 for human review; do not automatically merge or delete them.
   - Record missing, unreadable, duplicate-candidate, and inconsistent records with evidence.

5. **Prior-art review**
   - Read the full Wundram et al. MIDL 2024 paper named in the Master Plan.
   - Produce a factual comparison of that paper's method and GlaucoTrust's proposed method.
   - Do not claim novelty. Identify what is the same, different, and still uncertain, with page/section references.

6. **One-epoch compute benchmark**
   - Confirm the exact benchmark model, data availability, GPU and memory before running.
   - Run only the approved benchmark; record command, hardware, elapsed time, peak memory if available, configuration, commit, and raw output.
   - Estimate the planned classifier workload from measured evidence. Apply the Master Plan's rule: if projected compute exceeds 60 GPU-hours, use seeds 11 and 22 only (90 runs); otherwise retain all three seeds (135 runs).
   - If the benchmark cannot be performed or its method is underspecified, stop and ask. Do not invent a duration estimate.

7. **WP0 audit report and gate package**
   - Run `python scripts/audit.py` and preserve raw output.
   - Report every WP0 pass criterion and unresolved issue.
   - List the human confirmations still needed, especially PAPILA terms, gated data access/download, and GPU availability.

### WP0 stop condition
Do not start WP1 until the WP0 report is complete and the human explicitly approves G0. If PAPILA terms are not confirmed as permitting academic use, stop the project and ask the human to re-scope it, as specified by the Master Plan.

---

## G0 — Human approval after WP0

Antigravity must present the WP0 report and wait. The human reviews the dataset permission status, counts, label mapping, duplicate findings, prior-art comparison, compute estimate, and unresolved issues. No approval means no WP1.

## WP1 — Repository, environment, CI, contracts, and stub pipeline

**Master Plan sections:** 5, 7, 8, 9.  
**Required check:** `pytest -q`  
**Pass criterion:** fresh clone installs successfully and tests pass.

### WP1 tasks

1. Inspect existing repository state and agree on a safe baseline; preserve existing work.
2. Create/complete the planned repository structure and `pyproject.toml`.
3. Establish Python 3.12 and an exact dependency lock file for the stack listed in Master Plan section 8. Do not claim reproducibility without a lock file.
4. Implement the shared preprocessing/package and versioned model-bundle contract without introducing a new architecture.
5. Define and test the module contracts listed in Master Plan section 7: QualityService, Localizer, Segmenter, Anatomy, Classifier, DecisionService, Explainer, and ReportBuilder.
6. Implement the stub pipeline, health endpoint, and predict endpoint as specified. Stubs are for application wiring/tests only; do not place stub outputs in `reports/` as experimental results.
7. Add CI for Ruff and tests with stub models on each pull request.
8. Ensure CI and Git do not contain datasets, patient images, or checkpoints.
9. Verify a fresh-clone installation and run `pytest -q`.
10. Produce `reports/WP1.md`; stop for human review before WP2.

## WP2 — Manifest, masks, duplicate handling, and folds

**Master Plan sections:** 4, 6, 8, 9.  
**Required check:** `python scripts/make_splits.py --verify`  
**Pass criterion:** zero patient overlap; fold hash committed.

### WP2 tasks

1. Confirm all human-supplied datasets and approved access are present. Do not fetch gated data.
2. Build the one-row-per-eye manifest with exactly the required columns from section 4. Preserve raw labels and source identifiers.
3. Validate patient IDs, eye identifiers, labels, file paths, dataset versions, and image/mask associations.
4. Verify the two experts' disc/cup contours where available; do not use PAPILA masks to train or tune the localiser or segmenter.
5. Run SHA-256 and perceptual-hash duplicate checks. Route Hamming-distance ≤ 6 candidates to human review.
6. Create outer folds using patient-grouped StratifiedGroupKFold with split seeds 11, 22, and 33, as specified. Record any limitation if patient IDs are unavailable in any source.
7. Create the required inner grouped folds for later experiments, preserving the patient grouping rules.
8. Prove zero patient overlap across each relevant split with automated tests and `--verify` output.
9. Commit the split definition/hash and report it. Do not modify folds after seeing test performance.
10. Produce `reports/WP2.md`; stop for human review before WP3.

## WP3 — Disc localiser, crop, and quality gate

**Master Plan sections:** 5.1, 5.4, 8, 9.  
**Required check:** `python scripts/eval_localiser.py`  
**Pass criterion:** full disc inside crop on ≥95% of PAPILA eyes, both experts averaged.  
**Human gate:** G1.

### WP3 tasks

1. Implement the specified disc-only U-Net with EfficientNet-B0 encoder and 512-pixel letterboxed input.
2. Train the localiser only on permitted REFUGE/G1020 data; keep PAPILA out of its training and tuning inputs.
3. Implement the square crop: side length 3 × the larger disc bounding-box dimension, with black padding.
4. Implement localisation failure exactly as specified: fail if no disc component covers at least 0.1% of the image.
5. Implement the specified training loss, optimiser, learning rate, weight decay, batch size, epoch limit, patience, and validation split from section 5.1.
6. Implement the quality gate's reject/review rules from section 5.4. Review status must not remove eyes from evaluation metrics.
7. Evaluate the crop/localisation criterion on PAPILA using the specified expert averaging and report failures transparently. Evaluation is not permission to train or tune on PAPILA.
8. Run `python scripts/eval_localiser.py`; report per-eye evidence and aggregate pass criterion.
9. Produce `reports/WP3.md` and stop at G1.

**Mandatory clarification:** Master Plan section 9 says a failed G1 permits one retry “disclosed as PAPILA-informed”, while section 2 forbids PAPILA images/masks from training or tuning the localiser/segmenter. If a proposed retry would constitute tuning on PAPILA, these instructions conflict. Antigravity must not choose an interpretation; stop and obtain a written human decision before any retry.

## WP4 — Visual-only classifier baseline (B1)

**Master Plan sections:** 5.1, 6, 8, 9.  
**Required check:** `python scripts/run_cv.py --config configs/b1.yaml`  
**Pass criterion:** macro-F1 beats the majority-class baseline; rerun difference reported.  
**Human gate:** G2.

### WP4 tasks

1. Confirm WP2 manifest and folds are frozen and verified; confirm WP0 compute decision.
2. Implement the specified `timm` EfficientNet-B0 classifier using ImageNet weights and the localiser-derived 384 crop, never expert contours.
3. Implement training-fold class weighting, AdamW, batch size 16, five head-only epochs at learning rate 1e-3, then all layers, maximum 40 epochs, patience 8 on inner macro-F1.
4. Search only learning rates `{1e-4, 3e-5}`. Apply only the listed augmentations and ImageNet normalisation. Use training seed 42 where specified; keep experiment seeds distinct and documented as the plan requires.
5. Generate visual logits using the nested patient-grouped CV protocol. Do not use outer-test data for training, selection, or threshold setting.
6. Follow the compute rule exactly: 135 runs if all three seeds are retained, or 90 runs if the >60 GPU-hour rule selects seeds 11 and 22 only.
7. Use `scripts/evaluate_outer.py` exclusively to score outer-test folds and append immutable ledger entries with time, commit, config hash, and reason.
8. Compare macro-F1 against the majority-class baseline and report rerun difference. Include run IDs and raw outputs.
9. Produce `reports/WP4.md`; stop at G2.

## WP5 — Disc/cup segmenter and S0 evaluation

**Master Plan sections:** 5.1, 5.2, 6, 8, 9.  
**Required check:** `python scripts/eval_seg.py`  
**Pass criteria:** disc Dice ≥0.90; cup Dice ≥0.75; vCDR MAE ≤0.10; valid rate ≥90%; mean over experts.  
**Human gate:** G3.

### WP5 tasks

1. Confirm only approved REFUGE/G1020 data are used for segmenter training and validation.
2. Implement the specified two-channel sigmoid U-Net with EfficientNet-B0 encoder, 512-pixel crop, and 0.5 mask threshold.
3. Generate training crops from ground-truth discs with scale 2.5–3.5 and shift up to 10% of disc diameter.
4. Use the specified Dice + BCE loss, AdamW settings, batch size, epoch limit, patience, and external validation split. Group by patient where IDs exist; otherwise disclose the limitation.
5. Keep PAPILA images and expert masks out of segmenter training and tuning. Use PAPILA only for the planned segmentation evaluation.
6. Run S0 and evaluate against both experts; report each metric and the mean over experts.
7. Run `python scripts/eval_seg.py`; preserve per-eye outputs, run ID, configuration hash, and raw output.
8. Produce `reports/WP5.md`; stop at G3. Apply only the G3 retry/fallback rule in the Master Plan, and disclose the result.

## WP6 — TTA, vCDR computation, and uncertainty features

**Master Plan sections:** 5.2, 8, 9.  
**Required check:** `pytest -q tests/unit/test_anatomy.py`  
**Pass criterion:** geometry tests pass; features hashed.

### WP6 tasks

1. Implement exactly K=16 transforms: horizontal flip `{no, yes}` × rotation `{-10, -5, 5, 10}` × gamma `{0.9, 1.1}`.
2. Invert every predicted mask to original coordinates before anatomy calculations.
3. Implement largest-component extraction, outside-cup area check, validity rules, cup clipping to disc, and vCDR vertical-extent ratio exactly as section 5.2 specifies.
4. Compute mean, standard deviation, q05, q95, and valid rate over valid samples.
5. Set anatomy to null when valid rate is below 0.80; never replace unavailable anatomy with zero.
6. Preserve the definition that q05–q95 is a TTA spread, not a confidence interval.
7. Add the specified geometry, inverse-transform, known-vCDR synthetic-circle, and invalid-mask tests.
8. Hash the resulting feature outputs/configuration as required and preserve evidence.
9. Produce `reports/WP6.md`; stop for human approval before WP7.

## WP7 — Anatomy baselines, fusion, uncertainty control, and referral

**Master Plan sections:** 5.3, 6, 8, 9.  
**Required check:** `python scripts/run_cv.py --config configs/fusion.yaml`  
**Human gate:** G4.

### WP7 tasks

1. Implement B0 (point vCDR only), M1 (visual logits + mean vCDR), and M2 (M1 plus standard deviation, q05, q95, valid rate) using the specified L2 logistic regression and inner log-loss selection for C in `{0.01, 0.1, 1, 10}`.
2. Standardise fusion inputs and use balanced class weights. Fit fusion only on out-of-fold visual logits.
3. Exclude rows without valid anatomy from fusion training; use visual-only output for those test cases.
4. Ensure visual-only and fusion paths have separate temperatures and thresholds, fitted on cross-fitted inner predictions.
5. Apply the threshold definition: 20th percentile of calibrated maximum probability, target coverage 80%.
6. Force referral when quality is `review` or anatomy is unavailable. Report coverage including forced referrals.
7. Implement C1 with uncertainty features shuffled across patients, with training and test shuffled separately, using 20 permutations.
8. Implement R1 comparison of probability-based referral and vCDR-standard-deviation-based referral at 80% coverage. Report the threshold-only experiment and forced-referral coverage separately.
9. Report vCDR standard deviation against vCDR error (Spearman and error-detection AUROC) and against expert disagreement.
10. Run all experiments on identical cases and report fallback rates. Do not select the best seed.
11. Compute patient-level bootstrap intervals exactly as specified: 2,000 patient-level resamples; compute each seed's metric in each resample, then average.
12. Apply G4 exactly. Claim improvement only if (a) the 95% interval for M2 minus M1 macro-F1 excludes zero, (b) M2 beats the 95th percentile of C1, and (c) G3 passed. Otherwise report neutral or negative.
13. Produce `reports/WP7.md` with all run IDs, hashes, evidence, and gate decision. Stop at G4.

## WP8 — Calibration, referral curves, explanations, and robustness

**Master Plan sections:** 5.3–5.5, 6, 7, 9.  
**Required check:** `python scripts/report_reliability.py`  
**Pass criterion:** all section 6 metrics reported.

### WP8 tasks

1. Verify the chosen model path is consistent with G4; do not describe M2 as successful if G4 failed.
2. Complete calibration and reliability reporting for both visual-only and fusion paths, including the specified ECE (10 bins) and Brier score.
3. Complete referral/risk-coverage reporting, including area under the risk-coverage curve and the forced-referral coverage accounting.
4. Implement Grad-CAM on `conv_head` for the visual logit of the displayed class. Clearly state that Grad-CAM explains the visual encoder only; list anatomy coefficients separately.
5. Run R2 with exactly the specified blur sigma, brightness/contrast factors, and JPEG qualities.
6. Report all metrics from section 6: primary macro-F1; suspect recall; per-class precision, recall, specificity and F1; balanced accuracy; confusion matrix; one-vs-rest AUC; ECE; Brier; Dice; IoU; vCDR MAE; failed-localisation count; and required uncertainty/error analyses where applicable.
7. Ensure failures remain in evaluation accounting as specified; do not silently remove difficult samples.
8. Run `python scripts/report_reliability.py`, preserve raw outputs and run IDs, and produce `reports/WP8.md`.
9. Stop for human review before WP9.

## WP9 — Model bundle, inference application, security, and final demonstration

**Master Plan sections:** 5, 7, 8, 9, 11.  
**Required check:** `pytest -q`  
**Pass criterion:** all tests pass; fresh-clone demo works.

### WP9 tasks

1. Select the demo model using the Master Plan rule: refit M2 only if it passed G4; otherwise use B1. Do not report performance on the demo model's training data.
2. Build the demo bundle using the specified refit procedure and required model-bundle files/checksums. Do not include checkpoints in Git.
3. Implement real inference through one Flask process and one InferenceService; training and serving must share preprocessing and exchange a versioned bundle.
4. Implement the specified endpoints and HTTP/status behaviour from Master Plan section 7.
5. Validate response schema, model bundle checksums, class order, preprocessing version, threshold versions, and startup failure behaviour.
6. Implement the listed security controls: localhost only, debug off, upload re-encoding and EXIF stripping, generated names, pixel cap before decode, 24-hour image/artifact deletion, CSRF, no image/file names in logs, one inference at a time, safetensors weights and checksums.
7. Confirm audit logging schema and permitted artifact endpoints. Do not expose patient images or records beyond the approved local research workflow.
8. Run the complete test suite and Ruff; verify from a fresh clone that the demo installs and runs.
9. Produce `reports/WP9.md` and the final report using section 11. Do not deploy publicly; public deployment is explicitly out of scope.

---

## 5. Gate checklist

At each gate, Antigravity must provide the relevant report and a compact evidence index. The human must explicitly approve or reject the next stage.

| Gate | Required review before approval |
|---|---|
| G0 | WP0 counts, label mapping, permissions, duplicate audit, prior-art comparison, benchmark and compute decision |
| G1 | WP3 localiser results, crop criterion, no PAPILA training/tuning, and any retry decision |
| G2 | WP4 nested-CV baseline, majority-class comparison, rerun difference, split integrity, test ledger |
| G3 | WP5 segmentation metrics averaged over experts, validity and any permitted fallback decision |
| G4 | WP7 B0/M1/M2/C1/R1 results, bootstrap intervals, fallback/coverage reporting, and exact improvement rule |

After each approved gate, start only the next work package in the ordered list. Do not combine WPs for convenience.

## 6. Important plan issue to surface, not silently resolve

The Master Plan contains a potential conflict at G1: section 2 prohibits PAPILA from training or tuning the localiser/segmenter, while section 9 allows one failed-G1 retry described as “PAPILA-informed”. Any retry that changes the localiser/segmenter based on PAPILA performance may constitute prohibited tuning. This must be clarified by the human before a retry. Do not change this playbook or the Master Plan to settle it unilaterally.

The Master Plan's original WP0 and WP1/WP2 dates are 7–13 December and 14–20 December 2026. The current execution date is 20 December 2026. Treat any schedule slip as a reported deviation and obtain approval for any re-baselining; do not skip or compress the gates.

---

## 7. Copy/paste prompts for Antigravity

### Initial prompt — install the execution discipline and do WP0 only

```text
Read these two files completely:
1. docs/GlaucoTrust Master Plan.md
2. GlaucoTrust_Antigravity_Execution_Playbook.md

Authority: the Master Plan is the sole technical/research authority. The execution playbook only breaks its work into sequential tasks. If anything conflicts, stop and ask the human; do not choose an interpretation.

You must obey the non-negotiable rules and the required working method in the execution playbook. Work on one WP at a time. No automatic progression. A gate requires explicit written human approval.

CURRENT AUTHORIZATION: WP0 ONLY.

First inspect the workspace without changing or deleting anything. Then list:
- contradictions or ambiguities in the plan,
- missing details or unavailable prerequisites,
- human actions/permissions needed,
- actual repository, dataset and GPU status,
- your proposed small WP0 task sequence.

Do not write model code. Do not start WP1 or any other WP. Do not accept terms, register accounts, or download gated data. Do not invent metrics, run IDs, hashes, or benchmark estimates.

After any blocking human questions are answered, execute WP0 only as described in the playbook and Master Plan. Run the specified audit check if its prerequisites are available. Produce reports/WP0.md using the exact section 11 headings, attach raw evidence and identify every PASS/FAIL/BLOCKED/NOT RUN item. Stop and wait for explicit human approval of G0.
```

### Prompt template — use only after the prior gate is explicitly approved

```text
The human has explicitly approved the prior gate. Work on the next authorized work package only: [WP NUMBER AND NAME].

Before editing, reread the relevant Master Plan sections and the matching section of GlaucoTrust_Antigravity_Execution_Playbook.md. Inspect git status and existing files. Present the task breakdown and blockers first.

Implement only this WP. Do not start later WPs. Preserve all Master Plan rules, exact thresholds, splits, hashes, label mappings, and scope. Add tests as you implement. Run the exact required check. Preserve raw output and evidence. Do not fabricate or hand-edit results.

Create reports/WPn.md using the exact section 11 headings. Clearly mark PASS, FAIL, BLOCKED, or NOT RUN. End with the gate readiness decision and STOP. Wait for explicit written human approval before doing anything in the next WP.
```

---

## 8. Human review checklist before approving any gate

Do not approve a gate solely because Antigravity says “done”. Check:

- Are the exact required commands and raw outputs included?
- Does each PASS cite a real evidence file?
- Are run IDs, commit IDs, and config hashes traceable?
- Were any thresholds, tests, labels, hashes, splits, or evaluation rules changed?
- Is there any patient leakage or prohibited PAPILA use?
- Were any data, patient images, or checkpoints committed or placed in CI?
- Are failures and missing work disclosed rather than hidden?
- Does the report identify all human decisions still required?
- Has Antigravity stopped without starting the next WP?

**Approval wording:** The human should explicitly state, for example, `I approve G0. You are authorized to start WP1 only.` Do not treat any other message, silence, or implied intent as approval.
