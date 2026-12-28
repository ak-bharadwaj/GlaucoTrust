"""Kaggle T4 runner: rerun ONLY WP9 all-PAPILA B1 demo refit with balanced class weights.

Matches scripts/run_r2_and_demo.py lines 250-355 exactly (commit 79d489a):
- Balanced class weights: N / (3 * n_c) on all localized PAPILA eyes (485 eyes: 332/86/67).
- Hyperparameters: head 5 ep @ 1e-3, full 13 ep @ 1e-4, batch 16, seed 42, FP32.
- NEVER computes or reports training-set scores (Master Plan §7).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

COMMIT_SHA = "79d489a6d7a99b2e847165582a1c84abd32ab8b9"
EXPECTED_LOC_SHA = "36A5C493D71904C812605C6CBA779D399FF442BCD8E9C8C1BFC3A482BE19B801"
EXPECTED_FOLD_HASH = "237D08829B6B93D0AE90507BEFF887CA668625B5B2FED17D6AAEA2758BE5FE95"

REPO_DIR = Path("/tmp/GlaucoTrust")
PAPILA_STAGE = Path("/tmp/papila_stage")
OUT_DIR = Path("/kaggle/working/b1_demo_balanced")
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

    inner_script = Path("/tmp/fit_balanced_demo.py")
    inner_script.write_text(
        """
import csv, hashlib, json, random, sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/tmp/GlaucoTrust/src")
from glaucotrust.models.classifier import build_effb0_classifier, compute_balanced_class_weights, set_head_only_trainable
from glaucotrust.models.segmentation import MASK_THRESHOLD, UnetDiscLocalizer, build_unet_effb0, load_safetensors, save_safetensors
from glaucotrust.preprocessing.geometry import CLASSIFIER_SIZE, DEFAULT_CROP_SCALE, MIN_DISC_AREA_FRACTION, extract_square_crop, imagenet_normalize
from glaucotrust.quality.gate import fit_review_bounds

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

pap_src = Path(sys.argv[1])
manifest_csv = Path(sys.argv[2])
loc_ckpt = Path(sys.argv[3])
out_dir = Path(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
    manifest_rows = [r for r in csv.DictReader(fh) if r["dataset_id"] == "papila"]

img_files = {
    p.stem.upper(): p
    for p in sorted(pap_src.rglob("*"))
    if p.is_file()
    and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    and any(part.lower() == "fundusimages" for part in p.relative_to(pap_src).parts[:-1])
}
assert len(img_files) == 488

loc_m = build_unet_effb0(classes=1, encoder_weights=None)
load_safetensors(loc_m, loc_ckpt, device=device)
loc_m.to(device).eval()
loc_svc = UnetDiscLocalizer(
    loc_m, device=device, crop_scale=DEFAULT_CROP_SCALE,
    mask_threshold=MASK_THRESHOLD, min_disc_area_fraction=MIN_DISC_AREA_FRACTION,
)

clean_pil = []
demo_crops_dir = Path("/tmp/demo_crops_384")
demo_crops_dir.mkdir(parents=True, exist_ok=True)
demo_items = []
n_unloc = 0
for mr in sorted(manifest_rows, key=lambda x: x["image_id"]):
    iid = mr["image_id"]
    y = int(mr["label_raw"])
    with Image.open(img_files[iid]) as im:
        rgb = im.convert("RGB")
    clean_pil.append(rgb)
    l_res, _, _ = loc_svc.find_disc(rgb)
    if l_res.status != "ok" or l_res.crop_box_xyxy is None:
        n_unloc += 1
        continue
    c384, _ = extract_square_crop(rgb, l_res.crop_box_xyxy, out_size=CLASSIFIER_SIZE)
    cf = demo_crops_dir / f"{iid}.png"
    c384.save(cf, format="PNG")
    demo_items.append((cf, y))

review_bounds = fit_review_bounds(clean_pil)
del clean_pil, loc_m

class DemoDS(Dataset):
    def __len__(self):
        return len(demo_items)
    def __getitem__(self, idx):
        cf, y = demo_items[idx]
        with Image.open(cf) as im:
            rgb = im.convert("RGB")
        if random.random() < 0.5:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgb = rgb.rotate(random.uniform(-10.0, 10.0), resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
        rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.85, 1.15))
        rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.85, 1.15))
        return torch.from_numpy(imagenet_normalize(rgb)), int(y)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

cnt = Counter(y for _, y in demo_items)
c_weights = compute_balanced_class_weights([y for _, y in demo_items])
assert all(w != 1.0 for w in c_weights), f"Expected non-unit balanced weights, got {c_weights}"
g = torch.Generator()
g.manual_seed(42)
loader = DataLoader(DemoDS(), batch_size=16, shuffle=True, num_workers=2, generator=g)

demo_model = build_effb0_classifier(num_classes=3, pretrained=True).to(device)
crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(c_weights, dtype=torch.float32, device=device))

set_head_only_trainable(demo_model, head_only=True)
opt_h = torch.optim.AdamW([p for p in demo_model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
for _ in range(5):
    demo_model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt_h.zero_grad(set_to_none=True)
        crit(demo_model(x), y).backward()
        opt_h.step()

set_head_only_trainable(demo_model, head_only=False)
opt_f = torch.optim.AdamW(demo_model.parameters(), lr=1e-4, weight_decay=1e-4)
for _ in range(13):
    demo_model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt_f.zero_grad(set_to_none=True)
        crit(demo_model(x), y).backward()
        opt_f.step()

ckpt = out_dir / "classifier.safetensors"
save_safetensors(demo_model, ckpt)
meta = {
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "task": "wp9_all_papila_b1_demo_refit_balanced",
    "bundle_model_path": "B1",
    "git_commit": "79d489a6d7a99b2e847165582a1c84abd32ab8b9",
    "n_train_eyes": len(demo_items),
    "n_unlocalized_skipped": n_unloc,
    "class_counts": {str(k): int(cnt[k]) for k in (0, 1, 2)},
    "class_weights": [round(float(v), 6) for v in c_weights],
    "head_epochs": 5,
    "full_lr": 0.0001,
    "full_epochs": 13,
    "review_bounds_p01_p99": review_bounds,
    "checkpoint_sha256": sha256_file(ckpt),
    "note": "Balanced-weight B1 demo refit on all localized PAPILA eyes. Supersedes unweighted wp9 run (class_weights=[1,1,1]). Training-set scores are NEVER computed or reported (§7).",
}
(out_dir / "demo_refit_meta.json").write_text(json.dumps(meta, indent=2) + "\\n", encoding="utf-8")
print("DEMO_BALANCED_COMPLETE:", json.dumps(meta), flush=True)
""",
        encoding="utf-8",
    )
    run([
        "/opt/glaucotrust-py312/bin/python",
        str(inner_script),
        str(pap_src),
        str(manifest_csv),
        str(loc_ckpt),
        str(OUT_DIR),
    ], cwd=REPO_DIR)


if __name__ == "__main__":
    main()
