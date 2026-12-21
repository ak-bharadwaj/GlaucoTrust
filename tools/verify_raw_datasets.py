"""Reusable, strictly read-only validator for human-downloaded GlaucoTrust raw datasets.

Scope (preparation/verification only — NOT WP0 scripts/audit.py):
- Never downloads datasets, never extracts archives, never modifies or deletes files.
- Verifies archive sizes, MD5, and SHA-256 where official values are known.
- Lists ZIP contents safely (detects path-traversal / zip-slip & symlink entries).
- Runs CRC integrity check (zipfile.testzip()) on archives.
- Verifies image readability and mask pixel values.
- Inspects REFUGE1's 400 training images separately from its two 400-image test
  subsets (offline test / online test), without inventing counts.
- Reports missing masks/annotations without silently excluding any file.
- Warns if excluded datasets (G1020, REFUGE2) appear in data/raw/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
META_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".txt"}

PAPILA_EXPECTED = {
    "archive_name": "PAPILA.zip",
    "doi": "10.6084/m9.figshare.14798004.v2",
    "size_bytes": 590_857_635,
    "md5": "7d73fc5157d44b221a62ed5a4baf3779",
    "expected_dirs": ["FundusImages", "ClinicalData", "ExpertsSegmentations", "HelpCode"],
}

REFUGE1_EXPECTED_SUBSET_SIZE = 400


def hash_file(path: Path) -> dict[str, Any]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
    return {
        "path": str(path),
        "size_bytes": size,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest().upper(),
    }


def is_unsafe_member(info: zipfile.ZipInfo) -> str | None:
    norm = info.filename.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return "absolute_path"
    if ".." in norm.split("/"):
        return "parent_traversal"
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == stat.S_IFLNK:
        return "symlink"
    return None


def inspect_zip(
    zip_path: Path,
    expected_size: int | None = None,
    expected_md5: str | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = hash_file(zip_path)
    if expected_size is not None:
        info["expected_size_bytes"] = expected_size
        info["size_match"] = info["size_bytes"] == expected_size
    if expected_md5 is not None:
        info["expected_md5"] = expected_md5
        info["md5_match"] = info["md5"] == expected_md5

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            names = [m.filename for m in members]
            unsafe = [
                {"member": m.filename, "reason": reason}
                for m in members
                if (reason := is_unsafe_member(m)) is not None
            ]
            license_hits = [
                n for n in names
                if any(k in Path(n).name.lower() for k in ("license", "licence", "readme", "copying", "terms"))
            ]
            top_dirs = sorted(
                {n.replace("\\", "/").split("/", 1)[0] for n in names if "/" in n.replace("\\", "/")}
            )
            bad_crc = zf.testzip()
            info.update(
                {
                    "zip_readable": True,
                    "member_count": len(members),
                    "file_member_count": sum(1 for m in members if not m.is_dir()),
                    "uncompressed_bytes": sum(m.file_size for m in members),
                    "unsafe_members": unsafe,
                    "top_level_entries": top_dirs[:30],
                    "license_or_readme_members": license_hits,
                    "bad_crc_member": bad_crc,
                    "crc_ok": bad_crc is None,
                    "sample_members": names[:25],
                }
            )
    except Exception as exc:  # noqa: BLE001
        info.update({"zip_readable": False, "crc_ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return info


def check_images(paths: list[Path], sample_mask_values: bool = False) -> dict[str, Any]:
    try:
        from PIL import Image
    except ImportError:
        return {"checked": False, "reason": "Pillow not installed"}

    readable = 0
    unreadable: list[dict[str, str]] = []
    sizes: dict[str, int] = {}
    modes: dict[str, int] = {}
    unique_mask_vals: set[int] = set()
    non_standard_masks: list[str] = []

    for p in paths:
        try:
            with Image.open(p) as im:
                im.load()
                readable += 1
                sz = f"{im.width}x{im.height}"
                sizes[sz] = sizes.get(sz, 0) + 1
                modes[im.mode] = modes.get(im.mode, 0) + 1
                if sample_mask_values:
                    # For grayscale ('L') inspect raw values directly; for other modes
                    # convert to 'L' so RGB/palette BMPs are also checked.
                    gray = im if im.mode == "L" else im.convert("L")
                    vals = set(gray.getdata())
                    unique_mask_vals.update(vals)
                    if not vals.issubset({0, 128, 255}) and len(non_standard_masks) < 20:
                        non_standard_masks.append(f"{p.name} (mode={im.mode}): {sorted(vals)[:10]}")
        except Exception as exc:  # noqa: BLE001
            unreadable.append({"path": str(p), "error": f"{type(exc).__name__}: {exc}"})

    out: dict[str, Any] = {
        "checked": True,
        "total": len(paths),
        "readable": readable,
        "unreadable_count": len(unreadable),
        "unreadable_samples": unreadable[:50],
        "top_resolutions": dict(sorted(sizes.items(), key=lambda kv: -kv[1])[:10]),
        "modes": modes,
    }
    if sample_mask_values:
        out["unique_pixel_values_observed"] = sorted(unique_mask_vals)[:30]
        out["non_standard_mask_samples"] = non_standard_masks
    return out


def inspect_papila(papila_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"directory": str(papila_dir), "exists": papila_dir.exists(), "status": "missing"}
    if not papila_dir.exists():
        return res

    zips = sorted(papila_dir.glob("*.zip"))
    res["archives"] = [
        inspect_zip(
            z,
            expected_size=PAPILA_EXPECTED["size_bytes"] if z.name == PAPILA_EXPECTED["archive_name"] else None,
            expected_md5=PAPILA_EXPECTED["md5"] if z.name == PAPILA_EXPECTED["archive_name"] else None,
        )
        for z in zips
    ]

    all_files = [p for p in papila_dir.rglob("*") if p.is_file()]
    res["extracted_file_count"] = len([p for p in all_files if p.suffix.lower() != ".zip"])
    found_dirs = {p.name.lower() for p in papila_dir.rglob("*") if p.is_dir()}
    res["expected_dirs_present"] = {d: (d.lower() in found_dirs) for d in PAPILA_EXPECTED["expected_dirs"]}

    res["license_or_readme_files"] = [
        str(p.relative_to(papila_dir))
        for p in all_files
        if any(k in p.name.lower() for k in ("license", "licence", "readme", "copying", "terms"))
    ]

    img_files = sorted(p for p in all_files if p.suffix.lower() in IMAGE_EXTS)
    clinical_files = sorted(
        p for p in all_files
        if "clinicaldata" in str(p).lower() and p.suffix.lower() in META_EXTS
    )
    contour_files = sorted(
        p for p in all_files
        if "expertssegmentations" in str(p).lower() and p.suffix.lower() == ".txt"
    )

    res["image_count"] = len(img_files)
    res["image_check"] = check_images(img_files) if img_files else None
    res["clinical_files"] = [str(p.relative_to(papila_dir)) for p in clinical_files]
    res["expert_contour_txt_count"] = len(contour_files)

    if img_files and contour_files:
        contour_names = {p.name.lower() for p in contour_files}
        missing_annotations: list[str] = []
        for im in img_files:
            stem = im.stem.lower()
            for exp in ("exp1", "exp2"):
                for kind in ("disc", "cup"):
                    expected_name = f"{stem}_{kind}_{exp}.txt"
                    if expected_name not in contour_names:
                        missing_annotations.append(f"{im.name} missing {expected_name}")
        res["missing_expected_contour_count"] = len(missing_annotations)
        res["missing_expected_contour_samples"] = missing_annotations[:25]
    else:
        res["missing_expected_contour_count"] = None

    res["status"] = "empty" if (not zips and res["extracted_file_count"] == 0) else "inspected"
    return res


def _classify_refuge1_subset(rel_path: Path) -> str:
    parts_low = [part.lower() for part in rel_path.parts[:-1]]
    joined = "/".join(parts_low)
    if any(k in joined for k in ("train", "refuge-training")):
        return "training"
    if any(k in joined for k in ("offline", "validation", "val", "test1", "test_1")):
        return "offline_test"
    if any(k in joined for k in ("online", "onsite", "test2", "test_2")):
        return "online_test"
    if "test" in joined:
        return "test_unclassified"
    return "unclassified"


def _is_refuge_mask(rel_path: Path) -> bool:
    rel_low = str(rel_path).lower()
    return rel_path.suffix.lower() == ".bmp" or any(
        k in rel_low for k in ("mask", "annotation", "disc_cup", "disc-cup", "/gt/", "\\gt\\")
    )


def inspect_refuge1(refuge_dir: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"directory": str(refuge_dir), "exists": refuge_dir.exists(), "status": "missing"}
    if not refuge_dir.exists():
        return res

    zips = sorted(refuge_dir.rglob("*.zip"))
    res["archives"] = [inspect_zip(z) for z in zips]

    all_files = sorted(p for p in refuge_dir.rglob("*") if p.is_file() and p.suffix.lower() != ".zip")
    res["extracted_file_count"] = len(all_files)
    res["license_or_readme_files"] = [
        str(p.relative_to(refuge_dir))
        for p in all_files
        if any(k in p.name.lower() for k in ("license", "licence", "readme", "copying", "terms"))
    ]
    res["metadata_files"] = [
        str(p.relative_to(refuge_dir))
        for p in all_files
        if p.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls", ".json"}
    ]

    # Classify into REFUGE1's 400 training / 400 offline test / 400 online test subsets
    # without silently excluding any unclassified files.
    subset_buckets: dict[str, dict[str, list[Path]]] = {
        k: {"fundus": [], "masks": [], "meta": []}
        for k in ("training", "offline_test", "online_test", "test_unclassified", "unclassified")
    }
    for p in all_files:
        rel = p.relative_to(refuge_dir)
        bucket = _classify_refuge1_subset(rel)
        suf = p.suffix.lower()
        if suf in IMAGE_EXTS:
            if _is_refuge_mask(rel):
                subset_buckets[bucket]["masks"].append(p)
            else:
                subset_buckets[bucket]["fundus"].append(p)
        elif suf in META_EXTS:
            subset_buckets[bucket]["meta"].append(p)

    subsets_report: dict[str, Any] = {}
    for bucket_name, items in subset_buckets.items():
        fundus = items["fundus"]
        masks = items["masks"]
        mask_stems = {m.stem.lower() for m in masks}
        unmatched = [str(f.relative_to(refuge_dir)) for f in fundus if f.stem.lower() not in mask_stems]
        expected_n = (
            REFUGE1_EXPECTED_SUBSET_SIZE
            if bucket_name in ("training", "offline_test", "online_test")
            else None
        )
        subsets_report[bucket_name] = {
            "expected_fundus_count": expected_n,
            "fundus_count": len(fundus),
            "fundus_matches_expected": (len(fundus) == expected_n) if expected_n is not None else None,
            "mask_count": len(masks),
            "metadata_files": [str(m.relative_to(refuge_dir)) for m in items["meta"]],
            "fundus_without_matching_mask_count": len(unmatched),
            "fundus_without_matching_mask_samples": unmatched[:25],
            "fundus_check": check_images(fundus) if fundus else None,
            "mask_check": check_images(masks, sample_mask_values=True) if masks else None,
        }

    res["refuge1_subsets"] = subsets_report
    res["total_fundus_count"] = sum(v["fundus_count"] for v in subsets_report.values())
    res["total_mask_count"] = sum(v["mask_count"] for v in subsets_report.values())
    res["status"] = "empty" if (not zips and not all_files) else "inspected"
    return res


def check_excluded(raw_root: Path) -> dict[str, list[str]]:
    warnings: dict[str, list[str]] = {}
    if not raw_root.exists():
        return warnings
    for name in ("g1020", "refuge2"):
        matches = [str(p) for p in raw_root.iterdir() if name in p.name.lower()]
        if matches:
            warnings[name] = matches
    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only validator for GlaucoTrust raw datasets.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(r"D:\GlaucoTrust\data\raw"),
        help="Root directory containing papila/ and refuge1/ subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path (must NOT be placed in reports/ as a placeholder result).",
    )
    args = parser.parse_args()

    raw_root: Path = args.raw_root
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root),
        "mode": "read_only_validation",
        "excluded_dataset_warnings": check_excluded(raw_root),
        "papila": inspect_papila(raw_root / "papila"),
        "refuge1": inspect_refuge1(raw_root / "refuge1"),
    }

    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote validation report: {args.output}")
    print(text)

    if report["excluded_dataset_warnings"]:
        print("WARNING: Excluded dataset paths detected under data/raw/!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
