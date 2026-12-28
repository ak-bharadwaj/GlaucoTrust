"""Kaggle T4 runner: WP6 K=16 TTA anatomy extraction & uncertainty validity audit on PAPILA v2."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

COMMIT_SHA = "7eca56e0815341461b9c146f5b1aabd2ee73424d"
EXPECTED_LOC_SHA = "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801"
EXPECTED_SEG_SHA = "F649AC3027B2211CCA7C347E520D5EA14B86940D8FB20DD4DC8597F81E13C020"

REPO_DIR = Path("/tmp/GlaucoTrust")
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
    if sha256_file(loc_ckpt) != EXPECTED_LOC_SHA:
        raise RuntimeError("Localizer SHA mismatch!")
    if sha256_file(seg_ckpt) != EXPECTED_SEG_SHA:
        raise RuntimeError("Segmenter SHA mismatch!")

    pap_candidates = list(input_root.rglob("FundusImages"))
    if pap_candidates:
        pap_dir = pap_candidates[0].parent
    else:
        pap_zip = find_file(input_root, "PAPILA.zip")
        pap_dir = Path("/tmp/papila_ex")
        if pap_dir.exists():
            shutil.rmtree(pap_dir)
        pap_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pap_zip, "r") as zf:
            zf.extractall(pap_dir)

    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/extract_wp6_anatomy.py",
        "--localizer-checkpoint", str(loc_ckpt),
        "--segmenter-checkpoint", str(seg_ckpt),
        "--papila-dir", str(pap_dir),
        "--output-json", str(OUT_DIR / "wp6_anatomy_features.json"),
        "--output-csv", str(OUT_DIR / "wp6_anatomy_features.csv"),
    ], cwd=REPO_DIR)
    print("WP6_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
