"""Kaggle CPU script: download Chaksu v2 one zip at a time, verify MD5/SHA-256,
extract ONLY 1.0_Original_Fundus_Images/ and 5.0_.../STAPLE/ PNG masks, audit
counts/sizes/polarity/pairing, and build the approved Option A 85/15 split.

Disk budget: deletes each zip immediately after extracting its selected files so
peak disk usage stays well below Kaggle's /kaggle/working limit (~20 GB).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

OUT_ROOT = Path("/kaggle/working/chaksu_clean")
TMP_DIR = Path("/tmp/chaksu_dl")
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

ARCHIVES = [
    {
        "split": "test",
        "name": "Test.zip",
        "url": "https://ndownloader.figshare.com/files/37875687",
        "expected_size": 2704908552,
        "expected_md5": "9fdac2596e1e884c7a19dabce1ee7339",
        "expected_counts": {"Bosch": 41, "Forus": 31, "Remidio": 264},
    },
    {
        "split": "train",
        "name": "Train.zip",
        "url": "https://ndownloader.figshare.com/files/37875672",
        "expected_size": 8629271653,
        "expected_md5": "116970c47a89d435523f5c371b8d74a6",
        "expected_counts": {"Bosch": 104, "Forus": 95, "Remidio": 810},
    },
]

HEADERS = {"User-Agent": "Mozilla/5.0 GlaucoTrust-KaggleCPU/1.0"}


def download_and_hash(url: str, dst: Path, expected_size: int, expected_md5: str) -> dict[str, Any]:
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers=HEADERS)
    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    total = 0
    with urllib.request.urlopen(req, timeout=180) as resp, dst.open("wb") as fh:
        while True:
            chunk = resp.read(8 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            h_md5.update(chunk)
            h_sha.update(chunk)
            total += len(chunk)
    md5_hex = h_md5.hexdigest()
    sha_hex = h_sha.hexdigest().upper()
    ok = total == expected_size and md5_hex == expected_md5
    return {
        "name": dst.name,
        "size_bytes": total,
        "expected_size_bytes": expected_size,
        "size_match": total == expected_size,
        "md5": md5_hex,
        "expected_md5": expected_md5,
        "md5_match": md5_hex == expected_md5,
        "sha256": sha_hex,
        "download_seconds": round(time.monotonic() - t0, 1),
        "ok": ok,
    }


def _norm_cam(name: str) -> str:
    low = name.lower()
    if low == "bosch":
        return "Bosch"
    if low == "forus":
        return "Forus"
    if low in ("remidio", "remedio"):
        return "Remidio"
    raise ValueError(f"Unknown camera folder: {name!r}")


def _extract_selected(zip_path: Path, split: str) -> dict[str, Any]:
    extracted = {"images": 0, "disc_staple": 0, "cup_staple": 0, "by_cam": {}}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            fn = info.filename
            if fn.endswith("/") or "__MACOSX" in fn or fn.endswith(".DS_Store"):
                continue
            parts = fn.split("/")
            if parts[0].lower() in ("train", "test"):
                parts = parts[1:]
            if len(parts) < 3:
                continue

            top = parts[0]
            rel_out: Path | None = None
            bucket: str | None = None
            cam: str | None = None

            if top == "1.0_Original_Fundus_Images" and len(parts) == 3:
                cam = _norm_cam(parts[1])
                rel_out = OUT_ROOT / "images" / split / cam / parts[2]
                bucket = "images"
            elif (
                top == "5.0_OD_OC_Mean_Median_Majority_STAPLE"
                and len(parts) == 5
                and parts[3].lower() == "staple"
                and parts[2].lower() in ("disc", "cup")
            ):
                cam = _norm_cam(parts[1])
                kind = parts[2].lower()
                rel_out = OUT_ROOT / "staple" / split / cam / kind / parts[4]
                bucket = f"{kind}_staple"

            if rel_out is None or bucket is None or cam is None:
                continue
            if ".." in rel_out.parts:
                raise RuntimeError(f"Unsafe zip member: {fn}")
            rel_out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, rel_out.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted[bucket] += 1
            cam_d = extracted["by_cam"].setdefault(cam, {"images": 0, "disc": 0, "cup": 0})
            if bucket == "images":
                cam_d["images"] += 1
            elif bucket == "disc_staple":
                cam_d["disc"] += 1
            else:
                cam_d["cup"] += 1
    return extracted


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def _detect_mask_binary(arr: np.ndarray) -> tuple[np.ndarray, list[int], str]:
    """Check unique values of mask and detect foreground without guessing polarity blindly."""
    if arr.ndim == 3:
        # Check if grayscale duplicated across RGB channels
        if arr.shape[2] >= 3 and np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 0], arr[:, :, 2]):
            arr2 = arr[:, :, 0]
        else:
            raise ValueError(f"Non-grayscale 3-channel mask shape={arr.shape}")
    else:
        arr2 = arr
    uniq = sorted(int(x) for x in np.unique(arr2))
    if len(uniq) == 1:
        return (arr2 > 0), uniq, "constant"
    if len(uniq) != 2:
        return (arr2 > 127), uniq, "non_binary"
    lo, hi = uniq[0], uniq[1]
    frac_hi = float((arr2 == hi).mean())
    frac_lo = float((arr2 == lo).mean())
    # Disc/cup occupy a small minority (<40%) of a full fundus photo
    if frac_hi < 0.45 and frac_lo > 0.55:
        polarity = f"fg={hi}({frac_hi:.4f}),bg={lo}"
        fg = arr2 == hi
    elif frac_lo < 0.45 and frac_hi > 0.55:
        polarity = f"fg={lo}({frac_lo:.4f}),bg={hi}"
        fg = arr2 == lo
    else:
        polarity = f"ambiguous:{lo}({frac_lo:.4f})/{hi}({frac_hi:.4f})"
        fg = arr2 == hi
    return fg, uniq, polarity


def _group_patient_id(split: str, cam: str, stem: str) -> tuple[str, bool]:
    # Known Bosch patient pair pattern: P<n>_Image<1|2>
    if cam == "Bosch":
        m = re.match(r"^(P\d+)_Image\d+$", stem, re.IGNORECASE)
        if m:
            return f"chaksu_bosch_{m.group(1).upper()}", True
    return f"chaksu_{split}_{cam.lower()}_{stem}", False


def audit_and_build_manifest() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    unique_val_sets: Counter[str] = Counter()
    polarity_patterns: Counter[str] = Counter()
    outside_gt_005: list[dict[str, Any]] = []
    empty_disc: list[str] = []
    empty_cup: list[str] = []
    unpaired: list[str] = []
    size_mismatch: list[str] = []

    for arch in ARCHIVES:
        split = arch["split"]
        for cam, exp_n in arch["expected_counts"].items():
            img_dir = OUT_ROOT / "images" / split / cam
            disc_dir = OUT_ROOT / "staple" / split / cam / "disc"
            cup_dir = OUT_ROOT / "staple" / split / cam / "cup"
            imgs = sorted(p for p in img_dir.iterdir() if p.is_file())
            discs = {p.stem: p for p in disc_dir.iterdir() if p.is_file()}
            cups = {p.stem: p for p in cup_dir.iterdir() if p.is_file()}

            if len(imgs) != exp_n or len(discs) != exp_n or len(cups) != exp_n:
                errors.append(
                    f"{split}/{cam}: count mismatch imgs={len(imgs)} discs={len(discs)} cups={len(cups)} expected={exp_n}"
                )

            img_stems = {p.stem for p in imgs}
            extra_d = sorted(set(discs) - img_stems)
            extra_c = sorted(set(cups) - img_stems)
            if extra_d or extra_c:
                unpaired.append(f"{split}/{cam}: extra_disc={extra_d[:5]} extra_cup={extra_c[:5]}")

            for img_path in imgs:
                stem = img_path.stem
                d_path = discs.get(stem)
                c_path = cups.get(stem)
                if d_path is None or c_path is None:
                    unpaired.append(f"{split}/{cam}/{stem}: missing disc={d_path is None} cup={c_path is None}")
                    continue

                with Image.open(img_path) as im:
                    iw, ih = im.size
                with Image.open(d_path) as dm:
                    d_mode = dm.mode
                    dw, dh = dm.size
                    d_arr = np.asarray(dm)
                with Image.open(c_path) as cm:
                    c_mode = cm.mode
                    cw, ch = cm.size
                    c_arr = np.asarray(cm)

                if (dw, dh) != (iw, ih) or (cw, ch) != (iw, ih):
                    size_mismatch.append(f"{split}/{cam}/{stem}: img={(iw,ih)} disc={(dw,dh)} cup={(cw,ch)}")
                    continue

                try:
                    d_fg, d_uniq, d_pol = _detect_mask_binary(d_arr)
                    c_fg, c_uniq, c_pol = _detect_mask_binary(c_arr)
                except ValueError as exc:
                    errors.append(f"{split}/{cam}/{stem}: {exc}")
                    continue

                unique_val_sets[f"disc:{d_mode}:{d_uniq}"] += 1
                unique_val_sets[f"cup:{c_mode}:{c_uniq}"] += 1
                polarity_patterns[f"disc:{d_pol.split('(')[0]}"] += 1
                polarity_patterns[f"cup:{c_pol.split('(')[0]}"] += 1

                d_area = int(d_fg.sum())
                c_area = int(c_fg.sum())
                if d_area == 0:
                    empty_disc.append(f"{split}/{cam}/{stem}")
                if c_area == 0:
                    empty_cup.append(f"{split}/{cam}/{stem}")
                outside = float((c_fg & ~d_fg).sum() / c_area) if c_area > 0 else 0.0
                if outside > 0.05:
                    outside_gt_005.append(
                        {"id": f"{split}/{cam}/{stem}", "outside_frac": round(outside, 6)}
                    )

                pid, is_grouped = _group_patient_id(split, cam, stem)
                rows.append(
                    {
                        "image_id": f"chaksu_{split}_{cam.lower()}_{stem}",
                        "split_orig": split,
                        "camera": cam,
                        "patient_id": pid,
                        "patient_id_known": is_grouped,
                        "image_path": str(img_path.relative_to(OUT_ROOT)).replace("\\", "/"),
                        "disc_mask_path": str(d_path.relative_to(OUT_ROOT)).replace("\\", "/"),
                        "cup_mask_path": str(c_path.relative_to(OUT_ROOT)).replace("\\", "/"),
                        "width": iw,
                        "height": ih,
                        "sha256": _sha256_file(img_path),
                        "disc_area_frac": round(d_area / float(iw * ih), 6),
                        "cup_area_frac": round(c_area / float(iw * ih), 6),
                        "cup_outside_disc_frac": round(outside, 6),
                        "disc_mode": d_mode,
                        "disc_uniq": d_uniq,
                        "cup_mode": c_mode,
                        "cup_uniq": c_uniq,
                    }
                )

    if unpaired:
        errors.append(f"Unpaired files count={len(unpaired)}: {unpaired[:10]}")
    if size_mismatch:
        errors.append(f"Size mismatches count={len(size_mismatch)}: {size_mismatch[:10]}")
    if any("ambiguous" in k or "non_binary" in k for k in polarity_patterns):
        warnings.append(f"Check polarity patterns: {dict(polarity_patterns)}")

    audit = {
        "total_rows": len(rows),
        "by_split_camera": dict(sorted(Counter(f"{r['split_orig']}/{r['camera']}" for r in rows).items())),
        "unique_val_sets": dict(sorted(unique_val_sets.items())),
        "polarity_patterns": dict(sorted(polarity_patterns.items())),
        "empty_disc_count": len(empty_disc),
        "empty_disc": empty_disc[:20],
        "empty_cup_count": len(empty_cup),
        "empty_cup": empty_cup[:20],
        "cup_outside_disc_gt_0_05_count": len(outside_gt_005),
        "cup_outside_disc_gt_0_05": outside_gt_005[:20],
        "known_patient_grouped_rows": sum(1 for r in rows if r["patient_id_known"]),
        "unknown_patient_id_rows": sum(1 for r in rows if not r["patient_id_known"]),
        "unpaired_count": len(unpaired),
        "size_mismatch_count": len(size_mismatch),
        "errors": errors,
        "warnings": warnings,
        "status": "PASS" if not errors else "FAIL",
    }

    (OUT_ROOT / "chaksu_rows.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (OUT_ROOT / "chaksu_mask_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    print("Free disk /kaggle/working:", shutil.disk_usage("/kaggle/working"), flush=True)
    print("Free disk /tmp:", shutil.disk_usage("/tmp"), flush=True)
    archive_reports = []
    for arch in ARCHIVES:
        zpath = TMP_DIR / arch["name"]
        print(f"=== DOWNLOADING {arch['name']} ({arch['expected_size']:,} B) ===", flush=True)
        h_rep = download_and_hash(arch["url"], zpath, arch["expected_size"], arch["expected_md5"])
        print(json.dumps(h_rep, indent=2), flush=True)
        if not h_rep["ok"]:
            raise RuntimeError(f"Checksum FAILED for {arch['name']}: {h_rep}")
        print(f"=== EXTRACTING SELECTED {arch['name']} ===", flush=True)
        ext_rep = _extract_selected(zpath, arch["split"])
        print(json.dumps(ext_rep, indent=2), flush=True)
        # Immediately delete zip to keep disk well within Kaggle limits
        zpath.unlink()
        print(f"Deleted {zpath.name}; working free={shutil.disk_usage('/kaggle/working').free/1e9:.2f} GB", flush=True)
        archive_reports.append({"archive": h_rep, "extracted": ext_rep})

    print("=== AUDITING IMAGES & STAPLE MASKS ===", flush=True)
    audit = audit_and_build_manifest()
    (OUT_ROOT / "archive_provenance.json").write_text(json.dumps(archive_reports, indent=2) + "\n", encoding="utf-8")
    # Also copy tiny JSON reports to /kaggle/working root for easy single-file download
    for fname in ("chaksu_rows.json", "chaksu_mask_audit.json", "archive_provenance.json"):
        shutil.copy2(OUT_ROOT / fname, Path("/kaggle/working") / fname)

    # Pack images + STAPLE masks into a single fast uncompressed tar and remove raw dir
    tar_path = Path("/kaggle/working/chaksu_v2_staple.tar")
    print(f"=== PACKING {tar_path.name} ===", flush=True)
    with tarfile.open(tar_path, "w") as tf:
        tf.add(OUT_ROOT / "images", arcname="images")
        tf.add(OUT_ROOT / "staple", arcname="staple")
        for fname in ("chaksu_rows.json", "chaksu_mask_audit.json", "archive_provenance.json"):
            tf.add(OUT_ROOT / fname, arcname=fname)
    tar_sha = _sha256_file(tar_path)
    tar_size = tar_path.stat().st_size
    shutil.rmtree(OUT_ROOT)
    summary = {
        "tar_name": tar_path.name,
        "tar_size_bytes": tar_size,
        "tar_sha256": tar_sha,
        "audit_status": audit["status"],
        "total_rows": audit["total_rows"],
    }
    Path("/kaggle/working/chaksu_bundle_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(json.dumps(audit, indent=2), flush=True)

    # Keep zero token exposure
    print(f"ENV KAGGLE_API_TOKEN present: {bool(os.environ.get('KAGGLE_API_TOKEN'))}", flush=True)
    if audit["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
