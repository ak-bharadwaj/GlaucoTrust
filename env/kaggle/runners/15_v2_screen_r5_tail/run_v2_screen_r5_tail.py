"""Kaggle T4 runner: finish ONLY R5_convnext_tiny_448 outer folds o3 and o4 (inner folds only)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

COMMIT_SHA = "41f3a5071853efaad4278ad0db3d174a25b9342e"
EXPECTED_LOC_SHA = "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801"
EXPECTED_FOLD_HASH = "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95"

REPO_DIR = Path("/tmp/GlaucoTrust")
PAPILA_STAGE = Path("/tmp/papila_stage")
OUT_DIR = Path("/kaggle/working/R5_convnext_tiny_448")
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
    splits_json = PAPILA_STAGE / "data" / "splits" / "splits_papila.json"
    manifest_csv = PAPILA_STAGE / "data" / "manifests" / "papila_manifest.csv"
    assert json.loads(splits_json.read_text(encoding="utf-8"))["fold_hash"] == EXPECTED_FOLD_HASH

    helper = Path("/tmp/run_r5_tail_inner.py")
    helper.write_text(
        """
import json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, "/tmp/GlaucoTrust")
from scripts.train_v2_recipes import BASE_RECIPES, FULL_MAX_EPOCHS, FULL_PATIENCE, _prepare_crops, _train_one

t0 = time.monotonic()
device = "cuda" if torch.cuda.is_available() else "cpu"
splits = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
pap_src = Path(sys.argv[2])
manifest_csv = Path(sys.argv[3])
loc_ckpt = Path(sys.argv[4])
out_dir = Path(sys.argv[5])
out_dir.mkdir(parents=True, exist_ok=True)

cfg = BASE_RECIPES["R5_convnext_tiny_448"]
ci = _prepare_crops(
    papila_dir=pap_src,
    manifest_csv=manifest_csv,
    localizer_ckpt=loc_ckpt,
    crop_dir=Path("/tmp/v2_crops_448"),
    size=448,
    device=device,
)
sk = "s11"
outer_map = splits["outer_folds"][sk]
inner_by_outer = splits["inner_folds"][sk]

for of in (3, 4):
    inner_map = inner_by_outer[str(of)]
    assert all(outer_map[iid] != of for iid in inner_map), "LEAK: outer-test eye in inner map!"
    preds_oof = []
    fold_eps = []
    for inf in range(4):
        tr_ids = sorted(iid for iid, f in inner_map.items() if f != inf)
        va_ids = sorted(iid for iid, f in inner_map.items() if f == inf)
        res = _train_one(
            crop_index=ci,
            train_ids=tr_ids,
            val_ids=va_ids,
            arch=cfg["arch"],
            size=cfg["size"],
            aug_mode=cfg["aug"],
            full_lr=cfg["lr"],
            full_epochs_cap=FULL_MAX_EPOCHS,
            patience=FULL_PATIENCE,
            device=device,
        )
        fold_eps.append(int(res["best_epoch"]))
        preds_oof.extend(res["preds"].values())
        print(f"[SCREEN-TAIL] R5_convnext_tiny_448 o{of} i{inf} best_ep={res['best_epoch']} f1={res['best_val_macro_f1_single']} tta={res['best_val_macro_f1_tta']} ({res['elapsed_seconds']}s)", flush=True)
    preds_oof = sorted(preds_oof, key=lambda r: r["image_id"])
    saved = {
        "outer_fold": of,
        "best_epochs": fold_eps,
        "median_best_epoch": int(round(float(np.median(fold_eps)))),
        "predictions": preds_oof,
    }
    (out_dir / f"o{of}_inner_oof.json").write_text(json.dumps(saved, indent=2) + "\\n", encoding="utf-8")

print(f"R5_TAIL_COMPLETE elapsed_hours={(time.monotonic()-t0)/3600.0:.4f}", flush=True)
""",
        encoding="utf-8",
    )
    run([
        "/opt/glaucotrust-py312/bin/python",
        str(helper),
        str(splits_json),
        str(pap_src),
        str(manifest_csv),
        str(loc_ckpt),
        str(OUT_DIR),
    ], cwd=REPO_DIR)


if __name__ == "__main__":
    main()
