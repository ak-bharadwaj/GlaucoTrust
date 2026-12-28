"""Kaggle T4 runner: Chaksu v2 leave-one-camera-out hold-out (Bosch)."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

COMMIT_SHA = "94241c369c7af5d6ffbc87451966f39686b7e538"
EXPECTED_CHAKSU_TAR_SHA = "B1B59E20412C64E68412D0AB96FC4398B03935E25FA4C0613D390209CC15E78C"
REPO_DIR = Path("/tmp/GlaucoTrust")
CHAKSU_DIR = Path("/tmp/chaksu_extracted")
OUT_DIR = Path("/kaggle/working")


def run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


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

    tar_path = sorted(input_root.rglob("chaksu_v2_staple.tar"))[0]
    assert sha256_file(tar_path) == EXPECTED_CHAKSU_TAR_SHA
    if CHAKSU_DIR.exists():
        shutil.rmtree(CHAKSU_DIR)
    CHAKSU_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(CHAKSU_DIR, filter="data")

    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/run_chaksu_holdout.py",
        "--chaksu-dir", str(CHAKSU_DIR),
        "--target-camera", "Bosch",
        "--output-dir", str(OUT_DIR),
        "--n-draws", "500",
        "--decoder-draws", "100",
        "--mask-draws", "20",
        "--max-gpu-hours", "3.5",
    ], cwd=REPO_DIR)


if __name__ == "__main__":
    main()
