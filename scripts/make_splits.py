"""WP2 manifest builder, expert mask rasterizer, pHash duplicate check, and fold generator.

Authoritative references:
- docs/GlaucoTrust Master Plan.md §2 Rule 4, §4 (19-column manifest, pHash Hamming <= 6),
  §6 (5 outer StratifiedGroupKFold seeds 11, 22, 33; 4 inner grouped folds), §9 (WP2)
- docs/DECISIONS.md D1, D8, D11, D14, D16

Key guarantees:
- PAPILA v2 ONLY for now (REFUGE1 rows are added later after D1/D2).
- Uses canonical original contour TXT files ONLY (ignores 11 " 2.txt" copies per D16).
- Rasterizes both experts' disc/cup contours (col 0 = x, col 1 = y per HelpCode/utils.py).
- Never modifies raw files, never excludes or merges duplicate candidates automatically.
- Never uses clinical measurements as features; preserves label_raw verbatim.
- Outputs under data/manifests/, data/masks/, data/splits/ stay gitignored.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import sklearn
from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedGroupKFold

from glaucotrust.contracts.schemas import ManifestRow

MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "dataset_id",
    "dataset_version",
    "patient_id",
    "eye",
    "label_raw",
    "label_mapped",
    "image_path",
    "sha256",
    "phash",
    "disc_mask_exp1",
    "cup_mask_exp1",
    "disc_mask_exp2",
    "cup_mask_exp2",
    "role",
    "outer_fold_s11",
    "outer_fold_s22",
    "outer_fold_s33",
    "exclude_reason",
)

OUTER_SEEDS: tuple[int, ...] = (11, 22, 33)
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 4
MIN_SKLEARN_VERSION: tuple[int, int, int] = (1, 8, 0)
PHASH_HAMMING_THRESHOLD = 6
EXPECTED_PATIENTS = 244
EXPECTED_EYES = 488
EXPECTED_CLASS_COUNTS = {"0": 333, "1": 87, "2": 68}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _load_audit_module() -> Any:
    audit_path = Path(__file__).resolve().parent / "audit.py"
    spec = importlib.util.spec_from_file_location("glaucotrust_wp2_audit_reader", audit_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {audit_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def compute_phash64(img: Image.Image) -> str:
    return str(imagehash.phash(img, hash_size=8))


def hamming_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def rasterize_contour_txt(contour_path: Path, width: int, height: int) -> np.ndarray:
    """Rasterize PAPILA contour TXT (col 0 = x, col 1 = y) to binary uint8 mask (0/255)."""
    try:
        arr = np.loadtxt(contour_path, dtype=np.float64)
    except Exception as exc:
        raise ValueError(f"Unparseable contour file {contour_path.name}: {exc}") from exc
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError(f"Degenerate contour {contour_path.name}: shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite coordinates in contour {contour_path.name}")
    xs = arr[:, 0]
    ys = arr[:, 1]
    if xs.min() < 0 or xs.max() >= width or ys.min() < 0 or ys.max() >= height:
        raise ValueError(
            f"Out-of-bounds contour {contour_path.name}: "
            f"x=[{xs.min():.2f}, {xs.max():.2f}] (W={width}), "
            f"y=[{ys.min():.2f}, {ys.max():.2f}] (H={height})"
        )
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)
    pts = [(float(x), float(y)) for x, y in arr]
    draw.polygon(pts, fill=255)
    mask = np.asarray(mask_img, dtype=np.uint8)
    if int((mask > 0).sum()) == 0:
        raise ValueError(f"Empty rasterized mask for contour {contour_path.name}")
    return mask


def find_duplicate_candidates(
    entries: list[dict[str, str]],
    *,
    max_hamming: int = PHASH_HAMMING_THRESHOLD,
) -> list[dict[str, Any]]:
    """List all image pairs with 64-bit pHash Hamming distance <= max_hamming (never merges)."""
    candidates: list[dict[str, Any]] = []
    n = len(entries)
    for i in range(n):
        for j in range(i + 1, n):
            a = entries[i]
            b = entries[j]
            dist = hamming_hex(a["phash"], b["phash"])
            if dist <= max_hamming:
                candidates.append(
                    {
                        "image_id_a": a["image_id"],
                        "image_id_b": b["image_id"],
                        "patient_id_a": a["patient_id"],
                        "patient_id_b": b["patient_id"],
                        "same_patient": a["patient_id"] == b["patient_id"],
                        "hamming_distance": dist,
                        "phash_a": a["phash"],
                        "phash_b": b["phash"],
                    }
                )
    return sorted(
        candidates,
        key=lambda r: (r["same_patient"], r["hamming_distance"], r["image_id_a"], r["image_id_b"]),
    )


def check_sklearn_version(version_str: str | None = None) -> str:
    """Refuse scikit-learn < 1.8.0 (StratifiedGroupKFold shuffle=True bug, PR #32540)."""
    ver = sklearn.__version__ if version_str is None else version_str
    match = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?(.*)$", ver)
    if not match:
        raise RuntimeError(f"Unparseable scikit-learn version: {ver!r}")
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
    suffix = (match.group(4) or "").strip()
    is_prerelease = bool(re.match(r"^(?:a|b|rc|alpha|beta|dev|\.?dev)", suffix, re.IGNORECASE))
    release = (major, minor, patch)
    if release < MIN_SKLEARN_VERSION or (release == MIN_SKLEARN_VERSION and is_prerelease):
        min_str = ".".join(str(x) for x in MIN_SKLEARN_VERSION)
        raise RuntimeError(
            f"Refusing to run with scikit-learn {ver!r}: version >= {min_str} is required "
            "due to the StratifiedGroupKFold(shuffle=True) bug (scikit-learn PR #32540)."
        )
    return ver


def build_folds(
    entries: list[dict[str, str]],
    *,
    outer_seeds: tuple[int, ...] = OUTER_SEEDS,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
) -> dict[str, Any]:
    """Build patient-grouped stratified outer (5) and inner (4) folds for each seed."""
    sklearn_ver = check_sklearn_version()
    ordered = sorted(entries, key=lambda r: r["image_id"])
    image_ids = [r["image_id"] for r in ordered]
    y = np.array([int(r["label_raw"]) for r in ordered], dtype=np.int64)
    groups = np.array([r["patient_id"] for r in ordered])

    outer_map: dict[str, dict[str, int]] = {}
    inner_map: dict[str, dict[str, dict[str, int]]] = {}
    summary: dict[str, Any] = {}

    for seed in outer_seeds:
        seed_key = f"s{seed}"
        sgkf_outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
        outer_assign: dict[str, int] = {}
        inner_for_seed: dict[str, dict[str, int]] = {}
        outer_summary: list[dict[str, Any]] = []

        for fold_idx, (train_idx, test_idx) in enumerate(sgkf_outer.split(image_ids, y, groups)):
            for ti in test_idx:
                outer_assign[image_ids[ti]] = int(fold_idx)

            test_ids = [image_ids[ti] for ti in test_idx]
            test_patients = sorted({groups[ti] for ti in test_idx})
            test_classes = dict(sorted(Counter(str(y[ti]) for ti in test_idx).items()))

            # 4 inner grouped folds of this outer-train set
            train_ids = [image_ids[ti] for ti in train_idx]
            train_y = y[train_idx]
            train_groups = groups[train_idx]
            sgkf_inner = StratifiedGroupKFold(
                n_splits=n_inner,
                shuffle=True,
                random_state=seed * 100 + fold_idx,
            )
            inner_assign: dict[str, int] = {}
            inner_summary: list[dict[str, Any]] = []
            for in_idx, (_in_tr, in_va) in enumerate(sgkf_inner.split(train_ids, train_y, train_groups)):
                for k in in_va:
                    inner_assign[train_ids[k]] = int(in_idx)
                inner_summary.append(
                    {
                        "inner_fold": in_idx,
                        "eyes": len(in_va),
                        "patients": len({train_groups[k] for k in in_va}),
                        "class_counts_raw": dict(sorted(Counter(str(train_y[k]) for k in in_va).items())),
                    }
                )
            inner_for_seed[str(fold_idx)] = dict(sorted(inner_assign.items()))
            outer_summary.append(
                {
                    "outer_fold": fold_idx,
                    "test_eyes": len(test_ids),
                    "test_patients": len(test_patients),
                    "test_class_counts_raw": test_classes,
                    "inner_folds": inner_summary,
                }
            )

        outer_map[seed_key] = dict(sorted(outer_assign.items()))
        inner_map[seed_key] = inner_for_seed
        summary[seed_key] = outer_summary

    canonical_payload = json.dumps(
        {"outer_folds": outer_map, "inner_folds": inner_map},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    fold_hash = hashlib.sha256(canonical_payload).hexdigest().upper()
    return {
        "fold_hash": fold_hash,
        "sklearn_version": sklearn_ver,
        "outer_seeds": list(outer_seeds),
        "n_outer_folds": n_outer,
        "n_inner_folds": n_inner,
        "outer_folds": outer_map,
        "inner_folds": inner_map,
        "summary": summary,
    }


def _verify_fold_disjointness(
    entries: list[dict[str, str]],
    splits: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    patient_of = {r["image_id"]: r["patient_id"] for r in entries}
    all_ids = set(patient_of.keys())

    # Recompute deterministic fold hash
    canonical_payload = json.dumps(
        {"outer_folds": splits["outer_folds"], "inner_folds": splits["inner_folds"]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    recomputed = hashlib.sha256(canonical_payload).hexdigest().upper()
    if recomputed != splits.get("fold_hash"):
        errors.append(f"fold_hash mismatch: expected {splits.get('fold_hash')}, recomputed {recomputed}")

    for seed_key, outer_assign in splits["outer_folds"].items():
        if set(outer_assign.keys()) != all_ids:
            errors.append(f"{seed_key}: outer_folds image IDs do not match manifest")
            continue
        by_fold_pats: dict[int, set[str]] = {}
        for iid, fidx in outer_assign.items():
            by_fold_pats.setdefault(int(fidx), set()).add(patient_of[iid])
        fold_keys = sorted(by_fold_pats.keys())
        for i, f1 in enumerate(fold_keys):
            for f2 in fold_keys[i + 1 :]:
                overlap = by_fold_pats[f1] & by_fold_pats[f2]
                if overlap:
                    errors.append(f"{seed_key}: outer fold overlap between {f1} and {f2}: {sorted(overlap)}")

        # Inner folds for each outer fold
        for of_str, inner_assign in splits["inner_folds"][seed_key].items():
            of = int(of_str)
            expected_train_ids = {iid for iid, fidx in outer_assign.items() if int(fidx) != of}
            if set(inner_assign.keys()) != expected_train_ids:
                errors.append(f"{seed_key} outer {of}: inner fold image IDs != outer-train set")
                continue
            in_pats: dict[int, set[str]] = {}
            for iid, in_f in inner_assign.items():
                in_pats.setdefault(int(in_f), set()).add(patient_of[iid])
            in_keys = sorted(in_pats.keys())
            for i, f1 in enumerate(in_keys):
                for f2 in in_keys[i + 1 :]:
                    overlap = in_pats[f1] & in_pats[f2]
                    if overlap:
                        errors.append(
                            f"{seed_key} outer {of}: inner fold overlap {f1}/{f2}: {sorted(overlap)}"
                        )
    return errors


def build_papila_artifacts(
    *,
    papila_dir: Path,
    repo_root: Path,
    manifest_out: Path,
    masks_dir: Path,
    splits_out: Path,
    dups_out: Path,
    mask_audit_out: Path,
) -> dict[str, Any]:
    audit = _load_audit_module()
    all_files = sorted(p for p in papila_dir.rglob("*") if p.is_file() and p.suffix.lower() != ".zip")
    img_files = sorted(
        p
        for p in all_files
        if p.suffix.lower() in IMAGE_EXTS
        and any(part.lower() == "fundusimages" for part in p.relative_to(papila_dir).parts[:-1])
    )
    clinical_files = sorted(
        p
        for p in all_files
        if p.suffix.lower() in {".csv", ".tsv", ".xlsx"}
        and not p.name.startswith("~$")
        and any(part.lower() == "clinicaldata" for part in p.relative_to(papila_dir).parts[:-1])
    )
    records, parse_errors = audit.parse_clinical_records(clinical_files)
    if parse_errors:
        raise RuntimeError(f"Clinical parse errors: {parse_errors}")

    img_by_stem = {p.stem.upper(): p for p in img_files}

    # Map canonical contour files ONLY — explicitly ignore " 2.txt" copies (D16).
    canonical_contours: dict[str, Path] = {}
    ignored_d16_files: list[str] = []
    for p in sorted(all_files):
        if p.suffix.lower() != ".txt":
            continue
        if not any(part.lower() == "expertssegmentations" for part in p.relative_to(papila_dir).parts[:-1]):
            continue
        if p.name.endswith(" 2.txt"):
            ignored_d16_files.append(p.name)
            continue
        canonical_contours[p.name.lower()] = p

    masks_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, str]] = []
    outside_disc_warnings: list[dict[str, Any]] = []

    for rec in sorted(records, key=lambda r: (r["patient_id"], r["eye"])):
        pid = rec["patient_id"]
        eye = rec["eye"].upper()
        image_id = f"{pid}{eye}"
        img_path = img_by_stem.get(image_id)
        if img_path is None:
            raise FileNotFoundError(f"Missing fundus image for record {image_id}")

        sha256_hex = compute_sha256(img_path)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            phash_hex = compute_phash64(rgb)

        mask_rel_paths: dict[str, str] = {}
        for exp in ("exp1", "exp2"):
            masks_pair: dict[str, np.ndarray] = {}
            for kind in ("disc", "cup"):
                cname = f"{image_id.lower()}_{kind}_{exp}.txt"
                cpath = canonical_contours.get(cname)
                if cpath is None:
                    raise FileNotFoundError(f"Missing canonical contour {cname} for {image_id}")
                mask = rasterize_contour_txt(cpath, w, h)
                masks_pair[kind] = mask
                out_mask = masks_dir / f"{image_id}_{kind}_{exp}.png"
                Image.fromarray(mask, mode="L").save(out_mask, format="PNG")
                mask_rel_paths[f"{kind}_mask_{exp}"] = str(
                    out_mask.relative_to(repo_root)
                ).replace("\\", "/")

            cup_bin = masks_pair["cup"] > 0
            disc_bin = masks_pair["disc"] > 0
            cup_area = int(cup_bin.sum())
            outside_frac = float((cup_bin & ~disc_bin).sum() / cup_area) if cup_area > 0 else 0.0
            if outside_frac > 0.05:
                outside_disc_warnings.append(
                    {
                        "image_id": image_id,
                        "expert": exp,
                        "outside_cup_fraction": round(outside_frac, 6),
                    }
                )

        entries.append(
            {
                "image_id": image_id,
                "dataset_id": "papila",
                "dataset_version": "papila-v2",
                "patient_id": pid,
                "eye": eye,
                "label_raw": rec["label_raw"],
                "label_mapped": rec["label_mapped"],
                "image_path": str(img_path.relative_to(repo_root)).replace("\\", "/"),
                "sha256": sha256_hex,
                "phash": phash_hex,
                "disc_mask_exp1": mask_rel_paths["disc_mask_exp1"],
                "cup_mask_exp1": mask_rel_paths["cup_mask_exp1"],
                "disc_mask_exp2": mask_rel_paths["disc_mask_exp2"],
                "cup_mask_exp2": mask_rel_paths["cup_mask_exp2"],
                "role": "classification_and_seg_eval",
                "exclude_reason": "",
            }
        )

    dups = find_duplicate_candidates(entries, max_hamming=PHASH_HAMMING_THRESHOLD)
    splits = build_folds(entries)

    # Populate outer fold columns and validate EVERY row via approved D14 ManifestRow.
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for entry in entries:
            iid = entry["image_id"]
            row = {
                **entry,
                "outer_fold_s11": splits["outer_folds"]["s11"][iid],
                "outer_fold_s22": splits["outer_folds"]["s22"][iid],
                "outer_fold_s33": splits["outer_folds"]["s33"][iid],
            }
            ManifestRow.model_validate(row)
            writer.writerow(row)

    splits_out.parent.mkdir(parents=True, exist_ok=True)
    splits_out.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")

    dups_payload = {
        "max_hamming_distance": PHASH_HAMMING_THRESHOLD,
        "total_candidate_pairs": len(dups),
        "same_patient_pairs": sum(1 for d in dups if d["same_patient"]),
        "cross_patient_pairs": sum(1 for d in dups if not d["same_patient"]),
        "pairs": dups,
    }
    dups_out.write_text(json.dumps(dups_payload, indent=2) + "\n", encoding="utf-8")

    mask_audit = {
        "rasterized_mask_count": len(entries) * 4,
        "ignored_d16_duplicate_files": sorted(ignored_d16_files),
        "ignored_d16_count": len(ignored_d16_files),
        "gt_cup_outside_disc_gt_0_05_count": len(outside_disc_warnings),
        "gt_cup_outside_disc_gt_0_05": outside_disc_warnings,
    }
    mask_audit_out.write_text(json.dumps(mask_audit, indent=2) + "\n", encoding="utf-8")

    return {
        "patients": len({e["patient_id"] for e in entries}),
        "eyes": len(entries),
        "class_counts_raw": dict(sorted(Counter(e["label_raw"] for e in entries).items())),
        "sklearn_version": splits["sklearn_version"],
        "fold_hash": splits["fold_hash"],
        "duplicate_summary": {
            "total_candidate_pairs": dups_payload["total_candidate_pairs"],
            "same_patient_pairs": dups_payload["same_patient_pairs"],
            "cross_patient_pairs": dups_payload["cross_patient_pairs"],
        },
        "mask_audit_summary": {
            "rasterized_mask_count": mask_audit["rasterized_mask_count"],
            "ignored_d16_count": mask_audit["ignored_d16_count"],
            "gt_cup_outside_disc_gt_0_05_count": mask_audit["gt_cup_outside_disc_gt_0_05_count"],
        },
        "folds_summary": splits["summary"],
    }


def verify_artifacts(
    *,
    repo_root: Path,
    manifest_path: Path,
    splits_path: Path,
    expected_patients: int = EXPECTED_PATIENTS,
    expected_eyes: int = EXPECTED_EYES,
    expected_class_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    target_counts = expected_class_counts if expected_class_counts is not None else EXPECTED_CLASS_COUNTS
    errors: list[str] = []

    if not manifest_path.is_file():
        return {"status": "FAIL", "errors": [f"Missing manifest: {manifest_path}"]}
    if not splits_path.is_file():
        return {"status": "FAIL", "errors": [f"Missing splits: {splits_path}"]}

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            errors.append(f"Manifest columns mismatch: {reader.fieldnames}")
        rows = list(reader)

    if len(rows) != expected_eyes:
        errors.append(f"Expected {expected_eyes} eyes, got {len(rows)}")

    patients = {r["patient_id"] for r in rows}
    if len(patients) != expected_patients:
        errors.append(f"Expected {expected_patients} patients, got {len(patients)}")

    class_counts = dict(sorted(Counter(r["label_raw"] for r in rows).items()))
    if class_counts != target_counts:
        errors.append(f"Expected class counts {target_counts}, got {class_counts}")

    seen_ids: set[str] = set()
    for row in rows:
        iid = row["image_id"]
        if iid in seen_ids:
            errors.append(f"Duplicate image_id: {iid}")
        seen_ids.add(iid)
        # Validate row against approved D14 ManifestRow
        parsed = {
            **row,
            "outer_fold_s11": int(row["outer_fold_s11"]) if row["outer_fold_s11"] != "" else None,
            "outer_fold_s22": int(row["outer_fold_s22"]) if row["outer_fold_s22"] != "" else None,
            "outer_fold_s33": int(row["outer_fold_s33"]) if row["outer_fold_s33"] != "" else None,
        }
        try:
            ManifestRow.model_validate(parsed)
        except Exception as exc:
            errors.append(f"Invalid ManifestRow {iid}: {exc}")

        if " 2.txt" in str(row):
            errors.append(f"D16 violation: ' 2.txt' referenced in {iid}")

        img_file = repo_root / row["image_path"]
        if not img_file.is_file():
            errors.append(f"Missing image file for {iid}: {row['image_path']}")
        else:
            with Image.open(img_file) as im:
                iw, ih = im.size
            for col in ("disc_mask_exp1", "cup_mask_exp1", "disc_mask_exp2", "cup_mask_exp2"):
                mp = repo_root / row[col]
                if not mp.is_file():
                    errors.append(f"Missing mask {col} for {iid}: {row[col]}")
                else:
                    with Image.open(mp) as mm:
                        if mm.size != (iw, ih):
                            errors.append(f"Mask size mismatch for {iid} {col}: {mm.size} != {(iw, ih)}")
                        if int((np.asarray(mm, dtype=np.uint8) > 0).sum()) == 0:
                            errors.append(f"Empty mask for {iid} {col}")

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    errors.extend(_verify_fold_disjointness(rows, splits))

    return {
        "status": "PASS" if not errors else "FAIL",
        "patients": len(patients),
        "eyes": len(rows),
        "class_counts_raw": class_counts,
        "sklearn_version": splits.get("sklearn_version"),
        "fold_hash": splits.get("fold_hash"),
        "error_count": len(errors),
        "errors": errors[:50],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GlaucoTrust WP2 manifest, masks, pHash, and splits.")
    parser.add_argument("--repo-root", type=Path, default=Path(r"D:\GlaucoTrust"))
    parser.add_argument("--papila-dir", type=Path, default=None)
    parser.add_argument("--verify", action="store_true", help="Verify existing manifest, masks, and folds.")
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root
    papila_dir = args.papila_dir or (repo_root / "data" / "raw" / "papila")
    manifest_out = repo_root / "data" / "manifests" / "papila_manifest.csv"
    masks_dir = repo_root / "data" / "masks" / "papila"
    splits_out = repo_root / "data" / "splits" / "splits_papila.json"
    dups_out = repo_root / "data" / "manifests" / "duplicate_candidates.json"
    mask_audit_out = repo_root / "data" / "manifests" / "mask_audit.json"

    if args.verify:
        result = verify_artifacts(
            repo_root=repo_root,
            manifest_path=manifest_out,
            splits_path=splits_out,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "PASS" else 1

    try:
        check_sklearn_version()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    result = build_papila_artifacts(
        papila_dir=papila_dir,
        repo_root=repo_root,
        manifest_out=manifest_out,
        masks_dir=masks_dir,
        splits_out=splits_out,
        dups_out=dups_out,
        mask_audit_out=mask_audit_out,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
