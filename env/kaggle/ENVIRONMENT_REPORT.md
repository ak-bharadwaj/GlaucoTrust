# GlaucoTrust — Final Kaggle Python 3.12 Environment Acceptance Report (v2)

**Status:** **ACCEPTED (runtime & dependency checks passed on fresh Kaggle Tesla T4 container)** — **subject to human confirmation of the 6 h vs 30 h Kaggle GPU quota discrepancy**.  
**Scope:** Compute environment preparation and verification only. No datasets downloaded, no model training, no Master Plan changes, no WP0/WP1 implementation, no credentials saved.

---

## 1. Active Python 3.12 Verification & Execution Guard

**Verified on fresh Kaggle container (`bharadwajakshith/glaucotrust-env-setup-py312`, `kernelId: 153463204`, `versionNumber: 2`, `status: COMPLETE`):**

| Execution Path | Interpreter | Version | Result |
|---|---|---|---|
| Kaggle active batch notebook kernel | `/usr/bin/python3` | `3.13.16` | Expected base kernel (`active_notebook_kernel_is_py312: false`; untouched) |
| Direct call `/usr/bin/python3 verify_py312_env.py` (negative guard test) | `/usr/bin/python3` | `3.13.16` | **REFUSED cleanly (`exit code 1`)** |
| Explicit wrapper [run_py312.sh](run_py312.sh) | `/opt/glaucotrust-py312/bin/python` | **`3.12.15`** | **OK (`exit code 0`)** |
| Registered Jupyter kernelspec `glaucotrust-py312` (`KernelManager` probe) | `/opt/glaucotrust-py312/bin/python` | **`3.12.15`** | **OK (`torch 2.11.0+cu130`, `cuda_available: true`, `Tesla T4`)** |
| Base `/usr/bin/python3` after setup | `/usr/bin/python3` | `3.13.16` | Unmodified |

- Evidence: [kernel_probe_py312.json](evidence/kernel_probe_py312.json), [base_kernel_info.json](evidence/base_kernel_info.json).
- **Mandatory execution rule for future Kaggle runs:** Always invoke scripts through [run_py312.sh](run_py312.sh) (which asserts `sys.version_info[:2] == (3, 12)` and `sys.prefix == /opt/glaucotrust-py312`, refusing to fall back to Python 3.13) — or, in interactive UI sessions, explicitly switch the kernel picker to **`Python 3.12 (GlaucoTrust uv)`**. All GlaucoTrust entry scripts should also include the interpreter version guard used in [verify_py312_env.py](verify_py312_env.py#L29-L38).

Exact negative-guard stderr captured:
```text
ERROR: GlaucoTrust requires Python 3.12.x, refusing to run under 3.13.16 (/usr/bin/python3)
```

---

## 2. OpenCV Dependency Cleanup

### Root Cause (Proven via Metadata & Reverse Tree)
Evidence: [opencv_dependency_audit.txt](evidence/opencv_dependency_audit.txt).

- `grad-cam==1.5.7` **already declares `opencv-python-headless`** (not `opencv-python`) in `Requires-Dist`.
- `segmentation-models-pytorch==0.6.0`, `timm==1.0.32`, and `imagehash==5.0.3` do **not** declare any OpenCV package.
- Both `opencv-python` and `opencv-python-headless` appeared in v1 solely because our v1 `setup_py312_env.sh` explicitly requested `opencv-python` while `grad-cam==1.5.7` pulled `opencv-python-headless`.

### Cleanup Result
- Retained **only `opencv-python-headless==5.1.0.95`**.
- `opencv-python`: **`null` (not installed)**
- `opencv-contrib-python`: **`null` (not installed)**
- `opencv-contrib-python-headless`: **`null` (not installed)**
- `cv2.getBuildInformation()` confirmed **`GUI: NONE`**.
- Reverse tree: `opencv-python-headless v5.1.0.95 ← grad-cam v1.5.7`; reverse tree for `opencv-python`: empty.
- Note: `setup_py312_env.sh` v2 used `--no-deps` for `grad-cam==1.5.7` as a conservative safeguard (after installing all of its declared runtime dependencies); since `grad-cam==1.5.7` already declares `opencv-python-headless`, `--no-deps` is unnecessary once `opencv-python-headless` is declared in WP1's `pyproject.toml`. Keep the v2 script as-is for parity with the verified evidence.

### Dependency Consistency & Runtime Checks
- `uv pip check` exit code: **`0`** ([uv_pip_check_exit_code.txt](evidence/uv_pip_check_exit_code.txt)).
- `uv pip check` output ([uv_pip_check.txt](evidence/uv_pip_check.txt)):
  ```text
  Using Python 3.12.15 environment at: /opt/glaucotrust-py312
  Checked 103 packages in 1ms
  All installed packages are compatible
  ```
- Updated lock file: [requirements-kaggle-py312.lock](evidence/requirements-kaggle-py312.lock) (**103 packages**, down from 104 after removing `opencv-python`).
- Smoke tests (**6 / 6 passed** — [verify_py312_env.log](evidence/verify_py312_env.log)):
  - `cv2_preprocessing_and_imagehash`: `numpy=2.5.5, cv2=5.1.0, lap_var=864.94, png_roundtrip=(64, 64, 3), phash=9e75619686d99865, gui_flags=['GUI:                           NONE']`
  - `gradcam_end_to_end_cuda`: `device=cuda:0, cam_shape=(64, 64), overlay=(64, 64, 3)/uint8` *(tiny synthetic Conv2d stack, zero training, zero downloads)*
  - `safetensors_roundtrip`: save/load identical
  - `sklearn_smoke`: `LogReg classes=[0, 1, 2]`
  - `pydantic_flask_smoke`: Flask `test_client` + Pydantic v2 OK
  - `pytest_cli`: `pytest 9.2.0`

### Master Plan §8 Package Manifest (15 / 15 Verified)

| Master Plan Package | Distribution | Import / CLI | Version | Status |
|---|---|---|---|---|
| torch | `torch` | `torch` | `2.11.0+cu130` | OK |
| torchvision | `torchvision` | `torchvision` | `0.26.0+cu130` | OK |
| timm | `timm` | `timm` | `1.0.32` | OK |
| segmentation-models-pytorch | `segmentation-models-pytorch` | `segmentation_models_pytorch` | `0.6.0` | OK |
| OpenCV | `opencv-python-headless` | `cv2` | `5.1.0.95` | OK (`GUI: NONE`) |
| Pillow | `pillow` | `PIL` | `13.0.0` | OK |
| NumPy | `numpy` | `numpy` | `2.5.5` | OK |
| scikit-learn | `scikit-learn` | `sklearn` | `1.10.0` | OK |
| imagehash | `imagehash` | `imagehash` | `5.0.3` | OK |
| safetensors | `safetensors` | `safetensors` | `0.8.0` | OK |
| pydantic | `pydantic` | `pydantic` | `2.14.4` | OK |
| Flask | `flask` | `flask` | `3.1.3` | OK |
| pytorch-grad-cam | `grad-cam` | `pytorch_grad_cam` | `1.5.7` | OK |
| pytest | `pytest` | `pytest` | `9.2.0` | OK |
| ruff | `ruff` | `-m ruff` | `0.17.8` | OK |

### GPU Verification (`cuda:0`, Tesla T4)
Evidence: [env_verification_py312.json](evidence/env_verification_py312.json).
- Host: `Linux-6.18.55+-x86_64-with-glibc2.39`, Driver `580.178.04`, CUDA `13.0`, cuDNN `91900`
- GPUs: `2 × Tesla T4`, CC `7.5`, `14.56 GiB` (`15,636,037,632 B`) each, 40 SMs
- `4096×4096` FP32 `matmul`: `48.85 ms`, finite `True`
- `Conv2d` AMP FP16 fwd+bwd (`4×3×256×256`): loss `0.341133`, `90.03 ms`, finite `True`
- `torchvision.ops.nms` on CUDA: keep `[0]`
- Peak allocated / reserved VRAM: `0.325 GiB` / `0.369 GiB`
- `all_runtime_checks_passed`: **`true`**

---

## 3. Kaggle GPU Quota Verification

### Latest Raw API Response ([kaggle_quota_v2_after.json](evidence/kaggle_quota_v2_after.json))
```json
{
  "quotaRefreshTime": "2026-12-26T00:00:00.000Z",
  "gpuQuota": {
    "timeUsed": "1157.838491.0s",
    "timeReserved": "0s",
    "totalTimeAllowed": "21600s",
    "minimumTimeAllowed": "21600s",
    "hasEverRun": true
  },
  "tpuQuota": {
    "timeUsed": "0s",
    "timeReserved": "0s",
    "totalTimeAllowed": "72000s",
    "minimumTimeAllowed": "72000s"
  }
}
```
*(In SDK `repr`, `isPayToScaleEnabled` is `false` for both `gpuQuota` and `tpuQuota`.)*

### Quota Accounting (API Values Only — Nothing Assumed)

| Metric | Raw API Value | Hours |
|---|---:|---:|
| Total Allowed (`totalTimeAllowed`) | `21600s` (`minimumTimeAllowed: 21600s`) | **6.000 h** |
| Consumed (`timeUsed`, latest) | `1157.838491.0s` *(double-dot quirk in Kaggle API string)* | **0.322 h** (19 min 18 s) |
| Reserved (`timeReserved`) | `0s` | **0.000 h** |
| **Remaining** (`21600 - 1157.838491`) | **`20442.161509s`** | **5.678 h** (5 h 40 m 42 s) |
| Quota Refresh (`quotaRefreshTime`) | `2026-12-26T00:00:00.000Z` | Weekly reset |

### Quota Consumption Timeline Observed in This Session

| Snapshot | `timeUsed` | Delta vs previous | Remaining (of `21600s`) | Context |
|---|---:|---:|---:|---|
| 1 (pre-v1) | `356.576783s` | — | `21243.42s` (5.901 h) | Before our v1 push |
| 2 (post-v1, [kaggle_quota_after.json](evidence/kaggle_quota_after.json)) | `659.342993s` | `+302.77s` | `20940.66s` (5.817 h) | After v1 (~78 s run + likely idle interactive session) |
| 3 (pre-v2, ~4 min later) | `882.565297s` | **`+223.22s`** | `20717.43s` (5.755 h) | **No batch run from us** — active interactive GPU session draining quota |
| 4 (post-v2, [kaggle_quota_v2_after.json](evidence/kaggle_quota_v2_after.json)) | `1157.838491s` | `+275.27s` | `20442.16s` (5.678 h) | After v2 fresh container run |

### Why Does the API Report 6 Hours Instead of 30 Hours?
- **Verified facts from the API & Kaggle docs:** `get_accelerator_quota_statistics()` is the official Kaggle SDK endpoint (used by `kaggle quota`), and it explicitly returns `totalTimeAllowed = 21600s` (6 h) and `minimumTimeAllowed = 21600s` (6 h) with `isPayToScaleEnabled = false`.
- **What cannot be confirmed via API alone:** Why this differs from the 30-hour weekly GPU quota you observed in the UI. Possible explanations (**unverified hypotheses**, *not* conclusions):
  1. Per-account or current-week reduced quota / tier allocation reflected by the backend API (for example, temporary demand-based limit or account verification state).
  2. UI vs API reporting difference (e.g., UI showing nominal weekly 30 h ceiling while API returns a different pool/allocation or current-session/short-window cap).
  - **Action required (human):** Check Kaggle UI **Account / Settings → Quotas** (and **Active Events** pane) directly and screenshot/record the exact number shown. **Also immediately stop any idle interactive GPU session** (likely `notebookd782165caf`), since `timeUsed` grew by `+223s` with zero batch jobs running.

---

## 4. Reproducibility & Evidence Index

- **Fresh-container reproducibility confirmed:** Version 2 built `/opt/glaucotrust-py312` (`Python 3.12.15`) from scratch on a clean Kaggle Tesla T4 container and passed all runtime checks, OpenCV headless-only check, `uv pip check` (`exit 0`), and interpreter guard checks.
- **Scripts (local copies):**
  - [setup_py312_env.sh](setup_py312_env.sh)
  - [run_py312.sh](run_py312.sh)
  - [verify_py312_env.py](verify_py312_env.py)
  - [glaucotrust_kaggle_env_setup.ipynb](glaucotrust_kaggle_env_setup.ipynb)
- **All evidence under `env/kaggle/evidence/`:**
  - `base_kernel_info.json`
  - `env_verification_py312.json`
  - `kernel_probe_py312.json`
  - `opencv_dependency_audit.txt`
  - `requirements-kaggle-py312.lock` (103 packages)
  - `torch_constraints.txt`
  - `uv_pip_check.txt` (`All installed packages are compatible`)
  - `uv_pip_check_exit_code.txt` (`0`)
  - `setup_py312_env.log`
  - `verify_py312_env.log`
  - `kaggle_quota_after.json` (v1 snapshot)
  - `kaggle_quota_v2_after.json` (v2 snapshot)
- **Secret check:** Verified zero API tokens or credentials in `env/kaggle/` or `env/kaggle/evidence/`.
- **Existing project & Kaggle assets untouched:** `docs/GlaucoTrust Master Plan.md`, `GlaucoTrust_Antigravity_Execution_Playbook.md`, and `bharadwajakshith/notebookd782165caf` were not modified.

### Open Human Decisions Before WP0
1. Confirm actual weekly GPU quota in Kaggle UI **Settings → Quotas** (resolving `21600s` / 6 h API value vs 30 h UI value) and **power off any idle interactive GPU session** in **Active Events**.
2. Rotate the Kaggle API token that was pasted in chat if desired.
3. Resolve pre-existing WP0 blockers (PAPILA/REFUGE/G1020 licence confirmation & dataset access, full-text Wundram et al. MIDL 2024 review, `git init` / OneDrive workspace choice, and Master Plan clarifications).
4. Grant explicit written approval to begin **WP0** (with no WP0/WP1 code started until approved).
