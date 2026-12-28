"""Kaggle T4 runner: WP4 resumable B1 nested CV (seed 11: 45 of 135 runs + D10 rerun check).

Commit pinned: 4ef1cf5382a9f467ca8b15f28d143cfaff038a20
Rebuilds WP2 splits inside /tmp and hard-asserts exact committed fold_hash.
Uses G1-approved localizer_d21.safetensors crops (NEVER expert contours).
NEVER scores outer-test folds here — outer logits saved for scripts/evaluate_outer.py only.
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
EXPECTED_LOC_SHA = "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801"
EXPECTED_FOLD_HASH = "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95"
SEED = 11

REPO_DIR = Path("/tmp/GlaucoTrust")
WORK_DIR = Path(f"/kaggle/working/wp4_b1_s{SEED}")
PAPILA_STAGE = Path("/tmp/papila_stage")
WORK_DIR.mkdir(parents=True, exist_ok=True)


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
    if sha256_file(loc_ckpt) != EXPECTED_LOC_SHA:
        raise RuntimeError("Localizer checkpoint SHA mismatch!")

    # Stage PAPILA inside /tmp/papila_stage/data/raw/papila for make_splits.py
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

    # Rebuild manifest & splits and hard-assert exact committed WP2 fold_hash
    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/make_splits.py",
        "--repo-root", str(PAPILA_STAGE),
    ], cwd=REPO_DIR)
    splits_json = PAPILA_STAGE / "data" / "splits" / "splits_papila.json"
    manifest_csv = PAPILA_STAGE / "data" / "manifests" / "papila_manifest.csv"
    actual_fh = json.loads(splits_json.read_text(encoding="utf-8"))["fold_hash"]
    print(f"VERIFIED_FOLD_HASH={actual_fh} (expected={EXPECTED_FOLD_HASH})", flush=True)
    if actual_fh != EXPECTED_FOLD_HASH:
        raise RuntimeError(f"fold_hash mismatch! got={actual_fh} expected={EXPECTED_FOLD_HASH}")

    # Run all 45 runs for this seed + D10 rerun check on s11 outer fold 0
    cmd = [
        "bash", "env/kaggle/run_py312.sh", "scripts/run_cv.py",
        "--papila-dir", str(pap_src),
        "--manifest-csv", str(manifest_csv),
        "--splits-json", str(splits_json),
        "--localizer-checkpoint", str(loc_ckpt),
        "--work-dir", str(WORK_DIR),
        "--seeds", str(SEED),
        "--outer-folds", "0", "1", "2", "3", "4",
        "--max-gpu-hours", "10.0",
    ]
    if SEED == 11:
        cmd.append("--rerun-check")
    run(cmd, cwd=REPO_DIR)

    # Bundle JSON summaries (outer_preds, inner_oof, runs) into one clean tar for download
    out_tar = Path(f"/kaggle/working/wp4_b1_s{SEED}_json.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        for sub in ("runs", "outer_preds", "inner_oof"):
            if (WORK_DIR / sub).is_dir():
                tf.add(WORK_DIR / sub, arcname=sub)
        if (WORK_DIR / "rerun_check_s11_o0.json").is_file():
            tf.add(WORK_DIR / "rerun_check_s11_o0.json", arcname="rerun_check_s11_o0.json")
    print(f"WP4_S{SEED}_COMPLETE tar={out_tar.name} bytes={out_tar.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
