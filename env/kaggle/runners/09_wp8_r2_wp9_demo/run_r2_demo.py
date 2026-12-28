"""Kaggle T4 runner: WP8 R2 raw-image corruptions, Grad-CAM check & WP9 all-PAPILA B1 demo refit."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

COMMIT_SHA = "356cf1d3f64eff53dc4196b4bfcc68091da31ffc"
EXPECTED_LOC_SHA = "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801"
EXPECTED_FOLD_HASH = "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95"
VISUAL_TEMP = "3.32148"

REPO_DIR = Path("/tmp/GlaucoTrust")
PAPILA_STAGE = Path("/tmp/papila_stage")
OUT_DIR = Path("/kaggle/working/wp8_wp9_out")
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

    loc_ckpt = find_file(input_root, "localizer_d21.safetensors")
    assert sha256_file(loc_ckpt) == EXPECTED_LOC_SHA
    s11_ckpts_dir = find_file(input_root, "s11_o0_refit.safetensors").parent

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
    splits_json = PAPILA_STAGE / "data" / "splits" / "splits_papila.json"
    import json
    assert json.loads(splits_json.read_text(encoding="utf-8"))["fold_hash"] == EXPECTED_FOLD_HASH

    run([
        "bash", "env/kaggle/run_py312.sh", "scripts/run_r2_and_demo.py",
        "--papila-dir", str(pap_src),
        "--manifest-csv", str(manifest_csv),
        "--splits-json", str(splits_json),
        "--localizer-checkpoint", str(loc_ckpt),
        "--s11-checkpoints-dir", str(s11_ckpts_dir),
        "--selected-lr", "1e-4",
        "--median-epochs", "13",
        "--visual-temperature", str(VISUAL_TEMP),
        "--output-dir", str(OUT_DIR),
    ], cwd=REPO_DIR)
    for fn in ("r2_corruptions.json", "gradcam_check.json", "demo_refit_meta.json"):
        shutil.copy2(OUT_DIR / fn, Path("/kaggle/working") / fn)
    print("WP8_WP9_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
