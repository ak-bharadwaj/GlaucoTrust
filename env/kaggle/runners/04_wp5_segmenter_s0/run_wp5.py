"""Kaggle T4 runner: WP5 Chaksu-only 2-channel disc/cup segmenter + zero-shot S0 eval on PAPILA v2.

Commit pinned: 4ef1cf5382a9f467ca8b15f28d143cfaff038a20
Strict separation: D4 strictly applies to G3 — NO PAPILA-informed tuning or retries.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

COMMIT_SHA = "4ef1cf5382a9f467ca8b15f28d143cfaff038a20"
EXPECTED_CHAKSU_TAR_SHA = "B1B59E20412C64E68412D0AB96FC4398B03935E25FA4C0613D390209CC15E78C"
EXPECTED_CHAKSU_SPLIT_HASH = "9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127"
EXPECTED_LOC_SHA = "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801"

REPO_DIR = Path("/tmp/GlaucoTrust")
OUT_DIR = Path("/kaggle/working/wp5_out")
CHAKSU_DIR = Path("/tmp/chaksu_extracted")
PAPILA_DIR = Path("/tmp/papila_extracted")
OUT_DIR.mkdir(parents=True, exist_ok=True)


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

    # Verify approved G1 localizer checkpoint
    loc_ckpt = find_file(input_root, "localizer_d21.safetensors")
    loc_sha = sha256_file(loc_ckpt)
    print(f"localizer_d21.safetensors SHA-256: {loc_sha}", flush=True)
    if loc_sha != EXPECTED_LOC_SHA:
        raise RuntimeError(f"Localizer SHA mismatch: {loc_sha} != {EXPECTED_LOC_SHA}")

    # Extract verified Chaksu v2 STAPLE tar
    tar_path = find_file(input_root, "chaksu_v2_staple.tar")
    if sha256_file(tar_path) != EXPECTED_CHAKSU_TAR_SHA:
        raise RuntimeError("Chaksu tar SHA mismatch!")
    if CHAKSU_DIR.exists():
        shutil.rmtree(CHAKSU_DIR)
    CHAKSU_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(CHAKSU_DIR, filter="data")

    split_json = OUT_DIR / "splits_chaksu.json"
    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/build_chaksu_manifest.py",
        "--chaksu-rows", str(CHAKSU_DIR / "chaksu_rows.json"),
        "--manifest-out", "/tmp/chaksu_manifest.csv",
        "--split-out", str(split_json),
    ], cwd=REPO_DIR)
    actual_sh = json.loads(split_json.read_text(encoding="utf-8"))["summary"]["split_hash"]
    if actual_sh != EXPECTED_CHAKSU_SPLIT_HASH:
        raise RuntimeError(f"Split hash mismatch: {actual_sh}")

    # Train 2-channel disc/cup segmenter strictly on Chaksu (ZERO PAPILA!)
    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/train_segmenter.py",
        "--data-root", str(CHAKSU_DIR),
        "--split-json", str(split_json),
        "--output-dir", str(OUT_DIR),
        "--expected-fg", "255",
        "--batch-size", "8",
        "--lr", "3e-4",
        "--weight-decay", "1e-4",
        "--max-epochs", "100",
        "--patience", "15",
        "--seed", "42",
        "--num-workers", "2",
        "--max-train-hours", "4.0",
    ], cwd=REPO_DIR)

    # Locate PAPILA strictly for zero-shot S0 eval AFTER training finishes
    pap_candidates = list(input_root.rglob("FundusImages"))
    if pap_candidates:
        pap_dir = pap_candidates[0].parent
    else:
        pap_zip = find_file(input_root, "PAPILA.zip")
        if PAPILA_DIR.exists():
            shutil.rmtree(PAPILA_DIR)
        PAPILA_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pap_zip, "r") as zf:
            zf.extractall(PAPILA_DIR)
        pap_dir = PAPILA_DIR

    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/eval_seg.py",
        "--localizer-checkpoint", str(loc_ckpt),
        "--segmenter-checkpoint", str(OUT_DIR / "segmenter.safetensors"),
        "--papila-dir", str(pap_dir),
        "--output-json", str(OUT_DIR / "s0_eval_summary.json"),
        "--output-csv", str(OUT_DIR / "s0_eval_per_eye.csv"),
        "--crop-scale", "3.0",
    ], cwd=REPO_DIR)

    for fname in ("segmenter_train_metrics.json", "s0_eval_summary.json", "s0_eval_per_eye.csv"):
        shutil.copy2(OUT_DIR / fname, Path("/kaggle/working") / fname)
    print("WP5_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
