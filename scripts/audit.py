"""WP0 read-only dataset audit script for GlaucoTrust.

Scope (Master Plan §2, §4, §9; docs/DECISIONS.md D1–D8, D15):
- Reconciles PAPILA 244 patients / 488 eyes and class counts (333 / 87 / 68).
- Verifies raw label codes (0 healthy, 1 glaucoma, 2 suspect) while preserving
  `label_raw` unchanged. Never emits clinical measurements as model inputs.
- Checks OD/OS pairing, duplicate identifiers, missing images/annotations,
  corrupt images, dataset versions, and SHA-256 checksums.
- Validates the 19-column Master Plan §4 manifest structure when provided.
- Reports dataset exclusions (G1020 unavailable / REFUGE1-only fallback; REFUGE2 excluded).
- Emits clear PASS / FAIL / BLOCKED / NOT RUN statuses (D15).
- Does NOT implement pHash duplicate detection (deferred to WP2 per D8).
- Does NOT download data, modify raw files, or train models.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Expected constants from Master Plan §4
PAPILA_EXPECTED_PATIENTS = 244
PAPILA_EXPECTED_EYES = 488
PAPILA_EXPECTED_CLASS_COUNTS = {
    "0": 333,  # healthy
    "1": 87,   # glaucoma
    "2": 68,   # suspect
}
LABEL_MAP: dict[str, str] = {
    "0": "healthy",
    "1": "glaucoma",
    "2": "suspect",
}

PAPILA_V2_ARCHIVE = "PAPILA.zip"
PAPILA_V2_DOI = "10.6084/m9.figshare.14798004.v2"
PAPILA_V2_EXPECTED_SIZE = 590_857_635
PAPILA_V2_EXPECTED_MD5 = "7d73fc5157d44b221a62ed5a4baf3779"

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

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXCLUDED_DATASET_TOKENS = ("g1020", "refuge2")
EXPECTED_REFUGE1_SUBSET_COUNT = 400
VALID_STATUSES = {"PASS", "FAIL", "BLOCKED", "NOT RUN"}

_XLSX_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | BLOCKED | NOT RUN
    detail: str
    evidence: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {self.status!r}")


def map_raw_label(label_raw: Any) -> str:
    """Map PAPILA raw code (0, 1, 2) without mutating the source value."""
    if label_raw is None:
        raise ValueError("Missing raw label")
    key = str(label_raw).strip()
    if key.endswith(".0") and key[:-2] in LABEL_MAP:
        key = key[:-2]
    if key not in LABEL_MAP:
        raise ValueError(f"Invalid PAPILA raw label code: {label_raw!r} (expected 0, 1, or 2)")
    return LABEL_MAP[key]


def normalize_raw_label(label_raw: Any) -> str:
    """Normalize integer-formatted spreadsheet string while preserving code value."""
    key = str(label_raw).strip()
    if key.endswith(".0") and key[:-2].isdigit():
        return key[:-2]
    return key


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> tuple[bool, str]:
    actual = compute_sha256(path)
    return actual == expected_sha256.strip().upper(), actual


def _col_letters_to_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(idx - 1, 0)


def read_xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Minimal stdlib-only XLSX first-sheet reader (no openpyxl dependency)."""
    with zipfile.ZipFile(path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", _XLSX_NS):
                text = "".join(t.text or "" for t in si.findall(".//main:t", _XLSX_NS))
                shared.append(text)
        sheet_names = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_names:
            return []
        sroot = ET.fromstring(zf.read(sheet_names[0]))
        grid: list[list[str]] = []
        for row in sroot.findall(".//main:sheetData/main:row", _XLSX_NS):
            cells: dict[int, str] = {}
            max_col = -1
            for c in row.findall("main:c", _XLSX_NS):
                ref = c.attrib.get("r", "A1")
                col_idx = _col_letters_to_index(ref)
                max_col = max(max_col, col_idx)
                ctype = c.attrib.get("t")
                v_el = c.find("main:v", _XLSX_NS)
                is_el = c.find("main:is/main:t", _XLSX_NS)
                if ctype == "s" and v_el is not None and v_el.text is not None:
                    val = shared[int(v_el.text)]
                elif ctype == "inlineStr" and is_el is not None and is_el.text is not None:
                    val = is_el.text
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                else:
                    val = ""
                cells[col_idx] = val.strip()
            if max_col >= 0:
                grid.append([cells.get(i, "") for i in range(max_col + 1)])

    if not grid:
        return []
    headers = [h.strip() for h in grid[0]]
    rows: list[dict[str, str]] = []
    for raw in grid[1:]:
        if not any(cell.strip() for cell in raw):
            continue
        rows.append({headers[i]: (raw[i] if i < len(raw) else "") for i in range(len(headers))})
    return rows


def read_tabular_rows(path: Path) -> list[dict[str, str]]:
    suf = path.suffix.lower()
    if suf == ".xlsx":
        return read_xlsx_rows(path)
    delimiter = "\t" if suf == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in reader]


def _pick_column(headers: list[str], candidates: tuple[str, ...]) -> str | None:
    low_map = {h.lower(): h for h in headers}
    for cand in candidates:
        if cand in low_map:
            return low_map[cand]
    for h in headers:
        hl = h.lower()
        if any(cand in hl for cand in candidates):
            return h
    return None


def _normalize_patient_id(raw_pid: str) -> str:
    txt = str(raw_pid).strip()
    m = re.search(r"(\d+)", txt)
    if txt.upper().startswith("RET") and m:
        return f"RET{int(m.group(1)):03d}"
    if m and txt.lstrip("#").isdigit():
        return f"RET{int(m.group(1)):03d}"
    return txt.upper()


def _infer_eye_from_filename(name: str) -> str | None:
    low = name.lower()
    if "od" in low:
        return "OD"
    if "os" in low:
        return "OS"
    return None


def parse_clinical_records(
    clinical_files: list[Path],
) -> tuple[list[dict[str, str]], list[str]]:
    """Extract ONLY identity and diagnosis fields (never clinical measurements)."""
    records: list[dict[str, str]] = []
    errors: list[str] = []

    for cf in sorted(clinical_files):
        try:
            rows = read_tabular_rows(cf)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Unreadable clinical file {cf.name}: {type(exc).__name__}: {exc}")
            continue
        if not rows:
            errors.append(f"Empty clinical file: {cf.name}")
            continue

        headers = list(rows[0].keys())
        id_col = _pick_column(headers, ("id", "patient_id", "patient", "pat"))
        diag_col = _pick_column(headers, ("diagnosis", "label_raw", "label", "class"))
        eye_col = _pick_column(headers, ("eye", "laterality"))

        if id_col is None or diag_col is None:
            errors.append(
                f"Clinical file {cf.name} missing required ID/diagnosis columns "
                f"(found headers: {headers})"
            )
            continue

        inferred_eye = _infer_eye_from_filename(cf.name)
        for row_idx, row in enumerate(rows, start=2):
            raw_id = row.get(id_col, "").strip()
            raw_diag = row.get(diag_col, "").strip()
            if not raw_id and not raw_diag:
                continue
            eye = (row.get(eye_col, "").strip().upper() if eye_col else None) or inferred_eye or ""
            # Explicitly emit ONLY non-clinical identifiers and raw/mapped labels.
            rec: dict[str, str] = {
                "source_file": cf.name,
                "source_row": str(row_idx),
                "patient_id": _normalize_patient_id(raw_id),
                "eye": eye,
                "label_raw": normalize_raw_label(raw_diag),
                "label_mapped": "",
            }
            try:
                rec["label_mapped"] = map_raw_label(raw_diag)
            except ValueError as exc:
                errors.append(f"{cf.name} row {row_idx}: {exc}")
            records.append(rec)

    return records, errors


def check_od_os_pairing(records: list[dict[str, str]]) -> dict[str, Any]:
    by_patient: dict[str, list[str]] = {}
    duplicate_pairs: list[str] = []
    invalid_eyes: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for rec in records:
        pid = rec["patient_id"]
        eye = rec["eye"].upper()
        if eye not in ("OD", "OS"):
            invalid_eyes.append(f"{pid}:{eye!r}")
            continue
        pair = (pid, eye)
        if pair in seen_pairs:
            duplicate_pairs.append(f"{pid}:{eye}")
        seen_pairs.add(pair)
        by_patient.setdefault(pid, []).append(eye)

    missing_od = sorted(pid for pid, eyes in by_patient.items() if "OD" not in eyes)
    missing_os = sorted(pid for pid, eyes in by_patient.items() if "OS" not in eyes)
    return {
        "unique_patients": len(by_patient),
        "total_records": len(records),
        "missing_od_patients": missing_od,
        "missing_os_patients": missing_os,
        "duplicate_patient_eye_pairs": sorted(set(duplicate_pairs)),
        "invalid_eye_values": sorted(set(invalid_eyes)),
        "all_paired_ok": (
            not missing_od and not missing_os and not duplicate_pairs and not invalid_eyes
        ),
    }


def check_image_readability(img_paths: list[Path]) -> tuple[int, list[dict[str, str]]]:
    try:
        from PIL import Image
    except ImportError as exc:
        return 0, [{"path": "<pillow>", "error": f"ImportError: {exc}"}]

    readable = 0
    corrupt: list[dict[str, str]] = []
    for p in sorted(img_paths):
        try:
            with Image.open(p) as im:
                im.load()
            readable += 1
        except Exception as exc:  # noqa: BLE001
            corrupt.append({"path": str(p), "error": f"{type(exc).__name__}: {exc}"})
    return readable, corrupt


def validate_manifest_file(manifest_path: Path) -> CheckResult:
    if not manifest_path.exists():
        return CheckResult(
            name="manifest_structure",
            status="NOT RUN",
            detail=f"Manifest not present at {manifest_path} (scheduled for WP2).",
        )

    rows = read_tabular_rows(manifest_path)
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
        headers = list(csv.DictReader(fh).fieldnames or [])
    header_list = [h.strip() for h in headers]

    expected = list(MANIFEST_COLUMNS)
    missing_cols = [c for c in expected if c not in header_list]
    extra_cols = [c for c in header_list if c not in expected]
    order_ok = header_list == expected

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    dup_pairs: list[str] = []
    bad_labels: list[str] = []
    for idx, row in enumerate(rows, start=2):
        iid = row.get("image_id", "").strip()
        if iid in seen_ids:
            dup_ids.append(iid)
        seen_ids.add(iid)
        pid = row.get("patient_id", "").strip()
        eye = row.get("eye", "").strip().upper()
        if pid and eye:
            pair = (pid, eye)
            if pair in seen_pairs:
                dup_pairs.append(f"{pid}:{eye}")
            seen_pairs.add(pair)
        lr = row.get("label_raw", "").strip()
        lm = row.get("label_mapped", "").strip().lower()
        if lr:
            try:
                expected_lm = map_raw_label(lr)
                if lm and lm != expected_lm:
                    bad_labels.append(f"row {idx}: label_raw={lr} mapped={lm!r} != {expected_lm!r}")
            except ValueError as exc:
                bad_labels.append(f"row {idx}: {exc}")

    ok = not missing_cols and not extra_cols and order_ok and not dup_ids and not dup_pairs and not bad_labels
    return CheckResult(
        name="manifest_structure",
        status="PASS" if ok else "FAIL",
        detail=(
            f"Validated {len(rows)} manifest rows against 19 Master Plan §4 columns."
            if ok
            else "Manifest validation detected schema, duplicate, or label issues."
        ),
        evidence={
            "path": str(manifest_path),
            "row_count": len(rows),
            "order_matches_plan": order_ok,
            "missing_columns": missing_cols,
            "extra_columns": extra_cols,
            "duplicate_image_ids": sorted(set(dup_ids)),
            "duplicate_patient_eye_pairs": sorted(set(dup_pairs)),
            "label_errors": bad_labels[:25],
        },
    )


def audit_papila(
    papila_dir: Path,
    expected_patients: int = PAPILA_EXPECTED_PATIENTS,
    expected_eyes: int = PAPILA_EXPECTED_EYES,
    expected_class_counts: dict[str, int] | None = None,
) -> tuple[list[CheckResult], dict[str, Any]]:
    target_counts = expected_class_counts if expected_class_counts is not None else PAPILA_EXPECTED_CLASS_COUNTS
    checks: list[CheckResult] = []
    details: dict[str, Any] = {"directory": str(papila_dir), "expected_doi": PAPILA_V2_DOI}

    if not papila_dir.exists():
        checks.append(
            CheckResult(
                name="papila_presence",
                status="BLOCKED",
                detail=f"PAPILA directory not found at {papila_dir} (awaiting D1 human download).",
            )
        )
        checks.append(
            CheckResult(
                name="papila_version_checksum",
                status="NOT RUN",
                detail="PAPILA.zip not present; SHA-256/MD5 not yet computed.",
            )
        )
        checks.append(
            CheckResult(
                name="papila_reconciliation",
                status="NOT RUN",
                detail="244-patient / 488-eye reconciliation not yet executed (data missing).",
            )
        )
        return checks, details

    all_files = sorted(p for p in papila_dir.rglob("*") if p.is_file())
    if not all_files:
        checks.append(
            CheckResult(
                name="papila_presence",
                status="BLOCKED",
                detail=f"PAPILA directory {papila_dir} is empty (awaiting D1 human download).",
            )
        )
        return checks, details

    # Version & archive checksum verification
    zip_path = papila_dir / PAPILA_V2_ARCHIVE
    if zip_path.exists():
        size = zip_path.stat().st_size
        md5_hex = compute_md5(zip_path)
        sha256_hex = compute_sha256(zip_path)
        ok = (size == PAPILA_V2_EXPECTED_SIZE) and (md5_hex == PAPILA_V2_EXPECTED_MD5)
        details["archive"] = {
            "path": str(zip_path),
            "size_bytes": size,
            "expected_size_bytes": PAPILA_V2_EXPECTED_SIZE,
            "md5": md5_hex,
            "expected_md5": PAPILA_V2_EXPECTED_MD5,
            "sha256": sha256_hex,
        }
        checks.append(
            CheckResult(
                name="papila_version_checksum",
                status="PASS" if ok else "FAIL",
                detail=(
                    "PAPILA.zip matches official v2 size and MD5."
                    if ok
                    else f"PAPILA.zip mismatch (size={size}, md5={md5_hex})."
                ),
                evidence=details["archive"],
            )
        )
    else:
        checks.append(
            CheckResult(
                name="papila_version_checksum",
                status="NOT RUN",
                detail=f"{PAPILA_V2_ARCHIVE} not present in {papila_dir}.",
            )
        )

    # Image readability & SHA-256 checksums
    img_files = sorted(p for p in all_files if p.suffix.lower() in IMAGE_EXTS)
    if img_files:
        readable, corrupt = check_image_readability(img_files)
        img_sha256 = {str(p.relative_to(papila_dir)).replace("\\", "/"): compute_sha256(p) for p in img_files}
        details["image_count"] = len(img_files)
        details["readable_images"] = readable
        details["corrupt_images"] = corrupt
        details["image_sha256_count"] = len(img_sha256)
        checks.append(
            CheckResult(
                name="papila_images",
                status="PASS" if not corrupt else "FAIL",
                detail=f"Checked {len(img_files)} image(s): {readable} readable, {len(corrupt)} corrupt.",
                evidence={"total": len(img_files), "readable": readable, "corrupt": corrupt[:25]},
            )
        )
    else:
        checks.append(
            CheckResult(
                name="papila_images",
                status="FAIL",
                detail=f"No image files found under {papila_dir}.",
            )
        )

    # Clinical metadata inspection (identity + raw diagnosis only — NO clinical inputs)
    clinical_files = sorted(
        p for p in all_files
        if "clinicaldata" in str(p.relative_to(papila_dir)).lower()
        and p.suffix.lower() in {".csv", ".tsv", ".xlsx"}
    )
    if not clinical_files:
        checks.append(
            CheckResult(
                name="papila_clinical_labels",
                status="FAIL",
                detail="No ClinicalData CSV/TSV/XLSX files found.",
            )
        )
        return checks, details

    records, parse_errors = parse_clinical_records(clinical_files)
    pairing = check_od_os_pairing(records)

    class_counts: dict[str, int] = {}
    for rec in records:
        lr = rec["label_raw"]
        class_counts[lr] = class_counts.get(lr, 0) + 1

    counts_match = (
        pairing["unique_patients"] == expected_patients
        and pairing["total_records"] == expected_eyes
        and all(class_counts.get(k, 0) == v for k, v in target_counts.items())
        and set(class_counts.keys()).issubset(set(LABEL_MAP.keys()))
    )

    # Image <-> clinical record alignment & missing annotations
    img_stems = {p.stem.upper(): p for p in img_files}
    expected_eye_stems = {f"{r['patient_id']}{r['eye'].upper()}" for r in records if r["eye"] in ("OD", "OS")}
    missing_images = sorted(stem for stem in expected_eye_stems if stem not in img_stems)
    orphan_images = sorted(stem for stem in img_stems if stem not in expected_eye_stems)

    contour_files = sorted(
        p for p in all_files
        if "expertssegmentations" in str(p.relative_to(papila_dir)).lower() and p.suffix.lower() == ".txt"
    )
    contour_names = {p.name.lower() for p in contour_files}
    missing_contours: list[str] = []
    for p in img_files:
        stem_low = p.stem.lower()
        for exp in ("exp1", "exp2"):
            for kind in ("disc", "cup"):
                expected_name = f"{stem_low}_{kind}_{exp}.txt"
                if expected_name not in contour_names:
                    missing_contours.append(expected_name)

    reconcile_ok = (
        counts_match
        and pairing["all_paired_ok"]
        and not parse_errors
        and not missing_images
        and not missing_contours
    )
    details["reconciliation"] = {
        "unique_patients": pairing["unique_patients"],
        "expected_patients": expected_patients,
        "total_eye_records": pairing["total_records"],
        "expected_eyes": expected_eyes,
        "class_counts_raw": class_counts,
        "expected_class_counts_raw": target_counts,
        "label_map": LABEL_MAP,
        "pairing": pairing,
        "parse_errors": parse_errors,
        "missing_images_for_records": missing_images[:25],
        "orphan_images_without_record": orphan_images[:25],
        "contour_file_count": len(contour_files),
        "missing_contour_count": len(missing_contours),
        "missing_contour_samples": missing_contours[:25],
        "clinical_measurements_emitted": False,
    }
    checks.append(
        CheckResult(
            name="papila_reconciliation",
            status="PASS" if reconcile_ok else "FAIL",
            detail=(
                f"Reconciled {pairing['unique_patients']} patients / {pairing['total_records']} eyes "
                f"with raw class counts {class_counts} and complete annotations."
                if reconcile_ok
                else "PAPILA reconciliation failed (check counts, pairing, labels, images, or annotations)."
            ),
            evidence=details["reconciliation"],
        )
    )
    return checks, details


def audit_refuge1(refuge_dir: Path) -> tuple[list[CheckResult], dict[str, Any]]:
    checks: list[CheckResult] = []
    details: dict[str, Any] = {"directory": str(refuge_dir)}
    if not refuge_dir.exists() or not any(p.is_file() for p in refuge_dir.rglob("*")):
        checks.append(
            CheckResult(
                name="refuge1_presence",
                status="BLOCKED",
                detail=f"REFUGE1 directory missing or empty at {refuge_dir} (awaiting D1 human registration & download).",
            )
        )
        return checks, details

    all_files = sorted(p for p in refuge_dir.rglob("*") if p.is_file() and p.suffix.lower() != ".zip")
    buckets: dict[str, int] = {"training": 0, "offline_test": 0, "online_test": 0, "other": 0}
    for p in all_files:
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel_low = str(p.relative_to(refuge_dir)).lower()
        if any(k in rel_low for k in ("mask", "annotation", "/gt/", "\\gt\\")) or p.suffix.lower() == ".bmp":
            continue
        if "train" in rel_low:
            buckets["training"] += 1
        elif any(k in rel_low for k in ("offline", "val", "test1")):
            buckets["offline_test"] += 1
        elif any(k in rel_low for k in ("online", "onsite", "test2")):
            buckets["online_test"] += 1
        else:
            buckets["other"] += 1

    details["fundus_counts_by_subset"] = buckets
    details["expected_per_subset"] = EXPECTED_REFUGE1_SUBSET_COUNT
    checks.append(
        CheckResult(
            name="refuge1_presence",
            status="PASS" if buckets["training"] > 0 else "FAIL",
            detail=f"REFUGE1 files present; fundus counts by subset: {buckets}.",
            evidence=details,
        )
    )
    return checks, details


def audit_exclusions(raw_root: Path) -> CheckResult:
    unexpected: dict[str, list[str]] = {}
    if raw_root.exists():
        for token in EXCLUDED_DATASET_TOKENS:
            hits = [str(p.relative_to(raw_root)) for p in raw_root.iterdir() if token in p.name.lower()]
            if hits:
                unexpected[token] = hits
    status = "FAIL" if unexpected else "PASS"
    detail = (
        f"Excluded dataset(s) detected under {raw_root}: {unexpected}"
        if unexpected
        else "Excluded datasets absent (G1020 unavailable / REFUGE1-only fallback; REFUGE2 excluded per D2)."
    )
    return CheckResult(
        name="dataset_exclusions",
        status=status,
        detail=detail,
        evidence={
            "g1020_status": "UNAVAILABLE (REFUGE1-only fallback applied per Master Plan §4)",
            "refuge2_status": "EXCLUDED (per docs/DECISIONS.md D2)",
            "unexpected_present": unexpected,
        },
    )


def run_audit(
    raw_root: Path,
    manifest_path: Path | None = None,
    expected_patients: int = PAPILA_EXPECTED_PATIENTS,
    expected_eyes: int = PAPILA_EXPECTED_EYES,
    expected_class_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    checks: list[CheckResult] = []
    if not raw_root.exists():
        checks.append(
            CheckResult(
                name="raw_root_exists",
                status="FAIL",
                detail=f"Invalid raw dataset root path: {raw_root}",
            )
        )
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "raw_root": str(raw_root),
            "phash_deferred_to": "WP2 (docs/DECISIONS.md D8)",
            "overall_status": "FAIL",
            "checks": [asdict(c) for c in checks],
        }

    checks.append(audit_exclusions(raw_root))
    pap_checks, pap_details = audit_papila(
        raw_root / "papila",
        expected_patients=expected_patients,
        expected_eyes=expected_eyes,
        expected_class_counts=expected_class_counts,
    )
    checks.extend(pap_checks)
    ref_checks, ref_details = audit_refuge1(raw_root / "refuge1")
    checks.extend(ref_checks)

    if manifest_path is not None:
        checks.append(validate_manifest_file(manifest_path))

    # D6 benchmark is tracked as NOT RUN by this audit script (requires real data & T4).
    checks.append(
        CheckResult(
            name="d6_classifier_benchmark",
            status="NOT RUN",
            detail="EfficientNet-B0 FP32 benchmark not executed (requires real datasets & Tesla T4).",
        )
    )

    statuses = {c.status for c in checks}
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "BLOCKED" in statuses:
        overall = "BLOCKED"
    elif "NOT RUN" in statuses:
        overall = "NOT RUN"
    else:
        overall = "PASS"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "raw_root": str(raw_root),
        "phash_deferred_to": "WP2 (docs/DECISIONS.md D8)",
        "overall_status": overall,
        "checks": [asdict(c) for c in checks],
        "papila": pap_details,
        "refuge1": ref_details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="GlaucoTrust WP0 read-only dataset audit.")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(r"D:\GlaucoTrust\data\raw"),
        help="Root directory holding papila/ and refuge1/ subdirectories.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest CSV path to validate against the 19 Master Plan §4 columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON audit report (never write synthetic/placeholder reports to reports/).",
    )
    args = parser.parse_args()

    result = run_audit(raw_root=args.raw_root, manifest_path=args.manifest)
    text = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)

    if result["overall_status"] == "FAIL":
        return 1
    if result["overall_status"] == "BLOCKED":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
