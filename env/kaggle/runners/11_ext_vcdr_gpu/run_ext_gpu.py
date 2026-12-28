"""Kaggle T4 runner: post-hoc vCDR adaptation GPU arms (cup_threshold, number_only_decoder, mask_finetune)."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

COMMIT_SHA = "f8f819ce680ced66a387235ea3a98da6f41199bc"
EXPECTED_LOC_SHA = "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801"
EXPECTED_SEG_SHA = "F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020"
EXPECTED_CHAKSU_TAR_SHA = "B1B59E20412C64E68412D0AB96FC4398B03935E25FA4C0613D390209CC15E78C"

REPO_DIR = Path("/tmp/GlaucoTrust")
OUT_DIR = Path("/kaggle/working")
CHAKSU_DIR = Path("/tmp/chaksu_extracted")
PAPILA_STAGE = Path("/tmp/papila_stage")


def run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def find_file(root: Path, filename: str) -> Path:
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def main() -> None:
    input_root = Path("/kaggle/input")
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(["git", "clone", "https://github.com/ak-bharadwaj/GlaucoTrust.git", str(REPO_DIR)])
    run(["git", "checkout", COMMIT_SHA], cwd=REPO_DIR)

    if shutil.which("uv") is None:
        run(["python3", "-m", "pip", "install", "-q", "uv"])
    os.environ["GLAUCOTRUST_OUT_DIR"] = "/tmp/env_out"
    run(["bash", "env/kaggle/setup_py312_env.sh"], cwd=REPO_DIR)
    run(["uv", "pip", "install", "--python", "/opt/glaucotrust-py312/bin/python", "--no-deps", "-e", "."], cwd=REPO_DIR)

    loc_ckpt = find_file(input_root, "localizer_d21.safetensors")
    seg_ckpt = find_file(input_root, "segmenter.safetensors")
    chaksu_tar = find_file(input_root, "chaksu_v2_staple.tar")
    chaksu_split = find_file(input_root, "splits_chaksu.json")
    assert sha256_file(loc_ckpt) == EXPECTED_LOC_SHA
    assert sha256_file(seg_ckpt) == EXPECTED_SEG_SHA
    assert sha256_file(chaksu_tar) == EXPECTED_CHAKSU_TAR_SHA

    if CHAKSU_DIR.exists():
        shutil.rmtree(CHAKSU_DIR)
    CHAKSU_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(chaksu_tar, "r") as tf:
        tf.extractall(CHAKSU_DIR, filter="data")

    pap_candidates = list(input_root.rglob("FundusImages"))
    if pap_candidates:
        pap_src = pap_candidates[0].parent
    else:
        pap_zip = find_file(input_root, "PAPILA.zip")
        tmp_ex = Path("/tmp/papila_zip_ex")
        if tmp_ex.exists():
            shutil.rmtree(tmp_ex)
        tmp_ex.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pap_zip, "r") as zf:
            zf.extractall(tmp_ex)
        pap_src = tmp_ex

    stage_pap = PAPILA_STAGE / "data" / "raw" / "papila"
    stage_pap.parent.mkdir(parents=True, exist_ok=True)
    if stage_pap.exists():
        stage_pap.unlink()
    stage_pap.symlink_to(pap_src)

    run(["bash", "env/kaggle/run_py312.sh", "scripts/make_splits.py", "--repo-root", str(PAPILA_STAGE)], cwd=REPO_DIR)
    manifest_csv = PAPILA_STAGE / "data" / "manifests" / "papila_manifest.csv"

    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/run_extension_gpu.py",
        "--localizer-checkpoint", str(loc_ckpt),
        "--segmenter-checkpoint", str(seg_ckpt),
        "--papila-dir", str(pap_src),
        "--manifest-csv", str(manifest_csv),
        "--chaksu-dir", str(CHAKSU_DIR),
        "--chaksu-split-json", str(chaksu_split),
        "--draws-json", str(REPO_DIR / "reports" / "extension" / "draws_seed20261224.json"),
        "--output-json", str(OUT_DIR / "gpu_arms_summary.json"),
        "--decoder-draws", "500",
        "--mask-draws", "20",
        "--steps", "40",
        "--lr", "1e-4",
        "--source-weight", "1.0",
        "--source-pool-n", "128",
        "--max-gpu-hours", "4.0",
    ], cwd=REPO_DIR)
    print("EXTENSION_GPU_RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
