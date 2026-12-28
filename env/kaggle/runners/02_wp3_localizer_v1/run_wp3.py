"""Kaggle T4 runner: train WP3 disc localiser on Chákṣu v2 STAPLE masks & run zero-shot G1 eval on PAPILA v2.

Commit pinned: d588c4cb97a4a6557660e41280fe76974b151a4f
Strict separation: PAPILA never trains or tunes anything (Master Plan §2 Rule 4, D4).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

COMMIT_SHA = "d588c4cb97a4a6557660e41280fe76974b151a4f"
EXPECTED_CHAKSU_TAR_SHA = "B1B59E20412C64E68412D0AB96FC4398B03935E25FA4C0613D390209CC15E78C"
EXPECTED_CHAKSU_SPLIT_HASH = "9DE9A739C27A8F8D589D4B982CE4E98A3258A9DB2F3EB0A8946918A601988127"

REPO_DIR = Path("/tmp/GlaucoTrust")
OUT_DIR = Path("/kaggle/working/wp3_out")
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

    # 1. Clone repo at exact commit
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(["git", "clone", "https://github.com/ak-bharadwaj/GlaucoTrust.git", str(REPO_DIR)])
    run(["git", "checkout", COMMIT_SHA], cwd=REPO_DIR)

    # 2. Ensure uv + set up isolated Python 3.12.15 GPU env
    if shutil.which("uv") is None:
        run(["python3", "-m", "pip", "install", "-q", "uv"])
    os.environ["GLAUCOTRUST_OUT_DIR"] = "/tmp/env_out"
    run(["bash", "env/kaggle/setup_py312_env.sh"], cwd=REPO_DIR)
    run(["uv", "pip", "install", "--python", "/opt/glaucotrust-py312/bin/python", "--no-deps", "-e", "."], cwd=REPO_DIR)
    run(["bash", "env/kaggle/run_py312.sh", "-c", "import torch, timm, segmentation_models_pytorch, yaml, safetensors; print('ENV_OK', torch.__version__, torch.cuda.is_available())"], cwd=REPO_DIR)

    # 3. Extract verified Chákṣu v2 STAPLE tar
    tar_path = find_file(input_root, "chaksu_v2_staple.tar")
    actual_sha = sha256_file(tar_path)
    print(f"chaksu_v2_staple.tar SHA-256: {actual_sha}", flush=True)
    if actual_sha != EXPECTED_CHAKSU_TAR_SHA:
        raise RuntimeError(f"Chaksu tar SHA mismatch: {actual_sha} != {EXPECTED_CHAKSU_TAR_SHA}")
    if CHAKSU_DIR.exists():
        shutil.rmtree(CHAKSU_DIR)
    CHAKSU_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(CHAKSU_DIR, filter="data")

    # 4. Build Option A manifest & assert exact split_hash
    split_json = OUT_DIR / "splits_chaksu.json"
    manifest_csv = Path("/tmp/chaksu_manifest.csv")
    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/build_chaksu_manifest.py",
        "--chaksu-rows", str(CHAKSU_DIR / "chaksu_rows.json"),
        "--manifest-out", str(manifest_csv),
        "--split-out", str(split_json),
    ], cwd=REPO_DIR)
    import json
    actual_split_hash = json.loads(split_json.read_text(encoding="utf-8"))["summary"]["split_hash"]
    if actual_split_hash != EXPECTED_CHAKSU_SPLIT_HASH:
        raise RuntimeError(f"Split hash mismatch: {actual_split_hash} != {EXPECTED_CHAKSU_SPLIT_HASH}")
    print(f"VERIFIED_CHAKSU_SPLIT_HASH={actual_split_hash}", flush=True)

    # 5. Train disc localiser strictly on Chákṣu (ZERO PAPILA paths!)
    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/train_localizer.py",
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
        "--max-train-hours", "10.0",
    ], cwd=REPO_DIR)

    # 6. Locate or extract PAPILA v2 ONLY for zero-shot G1 evaluation (after training finished!)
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
    print(f"PAPILA_DIR={pap_dir}", flush=True)

    # 7. Zero-shot G1 evaluation (no tuning, no retries)
    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/eval_localiser.py",
        "--checkpoint", str(OUT_DIR / "localizer.safetensors"),
        "--papila-dir", str(pap_dir),
        "--output-json", str(OUT_DIR / "g1_eval_summary.json"),
        "--output-csv", str(OUT_DIR / "g1_eval_per_eye.csv"),
    ], cwd=REPO_DIR)

    # Copy small metric files to /kaggle/working root for direct fetch
    for fname in ("localizer_train_metrics.json", "g1_eval_summary.json", "g1_eval_per_eye.csv", "splits_chaksu.json"):
        shutil.copy2(OUT_DIR / fname, Path("/kaggle/working") / fname)
    print("WP3_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
