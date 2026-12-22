"""WP0 D6 EfficientNet-B0 classifier compute benchmark script (PREPARED — NOT RUN).

Protocol authority:
- docs/GlaucoTrust Master Plan.md §5.1, §6 (lines 119–120), §9 (WP0)
- docs/DECISIONS.md D3, D6, D10, D15

Key guarantees:
- Requires Python 3.12.x (refuses any other minor version).
- FP32 is the primary benchmark precision. AMP (FP16) is optional and refused
  unless --approve-amp is explicitly passed (per D10).
- Refuses to run without an existing, real PAPILA dataset directory containing
  FundusImages/ and ClinicalData/. Never runs synthetic GPU benchmarks and
  never fabricates timing measurements.
- Benchmarks ONLY timm `efficientnet_b0` classifier (384x384, batch 16,
  real DataLoader + §5.1 augmentations + ImageNet normalization + weighted CE
  + AdamW wd=1e-4, seed 42):
    * 1 head-only epoch (lr=1e-3, frozen backbone) -> t_head
    * 1 fully unfrozen epoch (lr=1e-4, all layers) -> t_full
- Applies the approved D6 conservative projection formula:
    projected_gpu_hours = 135 * (5 * t_head + 40 * t_full) / 3600
  If <= 60.0 -> KEEP_135_RUNS; if > 60.0 -> REDUCE_TO_90_RUNS.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REQUIRED_PYTHON = (3, 12)
EXPECTED_MODEL_NAME = "efficientnet_b0"
DEFAULT_IMAGE_SIZE = 384
DEFAULT_BATCH_SIZE = 16
DEFAULT_NUM_CLASSES = 3
DEFAULT_RUNS = 135
DEFAULT_HEAD_EPOCHS = 5
DEFAULT_FULL_EPOCHS = 40
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_HEAD_LR = 1e-3
DEFAULT_FULL_LR = 1e-4
DEFAULT_SEED = 42
GPU_HOUR_THRESHOLD = 60.0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LABEL_CODES = {"0": 0, "1": 1, "2": 2}


def check_python_version(version_info: tuple[int, ...] | None = None) -> tuple[bool, str]:
    """Verify interpreter major.minor matches Master Plan Python 3.12."""
    vi = version_info if version_info is not None else (sys.version_info.major, sys.version_info.minor)
    ok = (vi[0], vi[1]) == REQUIRED_PYTHON
    return ok, f"{vi[0]}.{vi[1]}"


def compute_projection(
    t_head_s: float,
    t_full_s: float,
    *,
    runs: int = DEFAULT_RUNS,
    head_epochs: int = DEFAULT_HEAD_EPOCHS,
    full_epochs: int = DEFAULT_FULL_EPOCHS,
    threshold_hours: float = GPU_HOUR_THRESHOLD,
) -> dict[str, Any]:
    """Compute conservative D6 GPU-hour projection without early-stopping discounts."""
    if not (math.isfinite(t_head_s) and t_head_s > 0):
        raise ValueError(f"t_head_s must be finite and > 0, got {t_head_s!r}")
    if not (math.isfinite(t_full_s) and t_full_s > 0):
        raise ValueError(f"t_full_s must be finite and > 0, got {t_full_s!r}")
    if runs <= 0 or head_epochs < 0 or full_epochs < 0:
        raise ValueError("runs must be > 0 and epoch counts must be >= 0")

    per_run_s = head_epochs * t_head_s + full_epochs * t_full_s
    total_s = runs * per_run_s
    total_hours = total_s / 3600.0
    decision = "KEEP_135_RUNS" if total_hours <= threshold_hours else "REDUCE_TO_90_RUNS"
    return {
        "formula": f"{runs} * ({head_epochs} * t_head + {full_epochs} * t_full) / 3600",
        "runs": runs,
        "head_epochs": head_epochs,
        "full_epochs": full_epochs,
        "t_head_seconds": t_head_s,
        "t_full_seconds": t_full_s,
        "projected_seconds_per_run": per_run_s,
        "projected_total_seconds": total_s,
        "projected_gpu_hours": total_hours,
        "threshold_hours": threshold_hours,
        "decision": decision,
    }


def _norm_pid(raw_pid: str) -> str:
    txt = str(raw_pid).strip().lstrip("#").strip()
    m = re.search(r"(\d+)", txt)
    if txt.upper().startswith("RET") and m:
        return f"RET{int(m.group(1)):03d}"
    if re.fullmatch(r"\d+(?:\.0+)?", txt):
        return f"RET{int(txt.split('.', 1)[0]):03d}"
    return txt.upper()


def _infer_eye(name: str) -> str | None:
    toks = set(re.split(r"[^a-z0-9]+", Path(name).stem.lower()))
    if "od" in toks and "os" not in toks:
        return "OD"
    if "os" in toks and "od" not in toks:
        return "OS"
    return None


def discover_papila_samples(
    papila_dir: Path,
    train_fraction: float = 0.8,
    seed: int = DEFAULT_SEED,
) -> tuple[list[tuple[Path, int]], dict[str, Any]]:
    """Load real PAPILA (image_path, label_raw_int) pairs using a patient-grouped 4/5 slice.

    Uses only image paths and raw diagnosis codes (0, 1, 2). Never loads clinical
    measurements as features.
    """
    if not papila_dir.exists():
        raise FileNotFoundError(f"PAPILA directory does not exist: {papila_dir}")

    # Import audit helpers if available for stdlib XLSX reading without openpyxl.
    audit_path = Path(__file__).resolve().parent / "audit.py"
    read_rows_fn = None
    if audit_path.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("glaucotrust_audit_reader", audit_path)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            read_rows_fn = mod.read_tabular_rows

    fundus_files = sorted(
        p
        for p in papila_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and any(part.lower() == "fundusimages" for part in p.relative_to(papila_dir).parts[:-1])
    )
    clinical_files = sorted(
        p
        for p in papila_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".csv", ".tsv", ".xlsx"}
        and not p.name.startswith("~$")
        and any(part.lower() == "clinicaldata" for part in p.relative_to(papila_dir).parts[:-1])
    )
    if not fundus_files or not clinical_files:
        raise FileNotFoundError(
            f"Incomplete real PAPILA directory {papila_dir}: "
            f"found {len(fundus_files)} FundusImages file(s), {len(clinical_files)} ClinicalData file(s)."
        )

    img_by_stem = {p.stem.upper(): p for p in fundus_files}
    by_patient: dict[str, list[tuple[Path, int]]] = {}
    for cf in clinical_files:
        if read_rows_fn is not None:
            rows = read_rows_fn(cf)
        else:
            delimiter = "\t" if cf.suffix.lower() == ".tsv" else ","
            with cf.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh, delimiter=delimiter)]
        if not rows:
            continue
        headers = list(rows[0].keys())
        id_col = next((h for h in headers if h.strip().lower() in {"id", "patient_id", "patient", "#"}), None)
        diag_col = next((h for h in headers if h.strip().lower() in {"diagnosis", "label_raw", "label"}), None)
        eye_col = next((h for h in headers if h.strip().lower() in {"eye", "laterality"}), None)
        if id_col is None or diag_col is None:
            continue
        inferred_eye = _infer_eye(cf.name)
        for row in rows:
            raw_id = row.get(id_col, "").strip()
            raw_diag = row.get(diag_col, "").strip()
            if not raw_id or not raw_diag:
                continue
            if raw_diag.endswith(".0") and raw_diag[:-2] in LABEL_CODES:
                raw_diag = raw_diag[:-2]
            if raw_diag not in LABEL_CODES:
                raise ValueError(f"Unexpected PAPILA raw label {raw_diag!r} in {cf.name}")
            eye = (row.get(eye_col, "").strip().upper() if eye_col else None) or inferred_eye
            if eye not in ("OD", "OS"):
                continue
            pid = _norm_pid(raw_id)
            img_path = img_by_stem.get(f"{pid}{eye}")
            if img_path is None:
                continue
            by_patient.setdefault(pid, []).append((img_path, LABEL_CODES[raw_diag]))

    patients = sorted(by_patient.keys())
    if not patients:
        raise RuntimeError(f"No matched (image, raw label) pairs discovered under {papila_dir}.")
    rng = random.Random(seed)
    rng.shuffle(patients)
    n_train_patients = max(1, round(len(patients) * train_fraction))
    train_patients = set(patients[:n_train_patients])
    samples = [item for pid in patients if pid in train_patients for item in by_patient[pid]]
    class_counts = [sum(1 for _, y in samples if y == c) for c in range(DEFAULT_NUM_CLASSES)]
    meta = {
        "total_patients_matched": len(patients),
        "benchmark_patients": len(train_patients),
        "benchmark_eyes": len(samples),
        "benchmark_class_counts": {"0": class_counts[0], "1": class_counts[1], "2": class_counts[2]},
    }
    return samples, meta


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import timm
    import torch
    from PIL import Image
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the D6 Tesla T4 benchmark (cuda not available).")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    samples, data_meta = discover_papila_samples(args.data_dir, seed=args.seed)

    class _PapilaBenchmarkDataset(Dataset):
        def __init__(self, items: list[tuple[Path, int]], transform: Any) -> None:
            self.items = items
            self.transform = transform

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[Any, int]:
            path, label = self.items[idx]
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                tensor = self.transform(rgb)
            return tensor, label

    # Master Plan §5.1 classifier augmentations & ImageNet normalization
    tfm = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    dataset = _PapilaBenchmarkDataset(samples, tfm)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device("cuda:0")
    gpu_props = torch.cuda.get_device_properties(device)

    # D10 balanced class weights: N / (3 * n_c)
    n_total = len(samples)
    weights = []
    for c in range(DEFAULT_NUM_CLASSES):
        n_c = sum(1 for _, y in samples if y == c)
        weights.append(n_total / (DEFAULT_NUM_CLASSES * max(n_c, 1)))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    model = timm.create_model(
        EXPECTED_MODEL_NAME,
        pretrained=not args.no_pretrained,
        num_classes=DEFAULT_NUM_CLASSES,
    ).to(device)

    use_amp = args.precision == "amp_fp16"

    def _run_one_epoch(optimizer: torch.optim.Optimizer) -> tuple[float, int, float]:
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu())
            n_batches += 1
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        return elapsed, n_batches, peak_mib

    # Optional tiny CUDA warmup (excluded from timing, disclosed in report)
    if args.warmup_batches > 0:
        model.train()
        opt_w = torch.optim.AdamW(model.parameters(), lr=DEFAULT_FULL_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
        it = iter(loader)
        for _ in range(args.warmup_batches):
            try:
                xb, yb = next(it)
            except StopIteration:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt_w.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(xb), yb)
            loss.backward()
            opt_w.step()
        torch.cuda.synchronize(device)

    # Phase 1: head-only epoch (lr=1e-3, frozen backbone)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier")
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt_head = torch.optim.AdamW(head_params, lr=DEFAULT_HEAD_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
    t_head_s, head_batches, head_peak_mib = _run_one_epoch(opt_head)

    # Phase 2: fully unfrozen epoch (lr=1e-4, all layers)
    for param in model.parameters():
        param.requires_grad = True
    opt_full = torch.optim.AdamW(model.parameters(), lr=DEFAULT_FULL_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
    t_full_s, full_batches, full_peak_mib = _run_one_epoch(opt_full)

    projection = compute_projection(t_head_s, t_full_s)

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": "COMPLETED",
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "timm_version": timm.__version__,
        "gpu_name": gpu_props.name,
        "gpu_vram_gib": round(gpu_props.total_memory / (1024**3), 2),
        "model": EXPECTED_MODEL_NAME,
        "pretrained": not args.no_pretrained,
        "precision": args.precision,
        "amp_approved_flag_passed": bool(args.approve_amp),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "warmup_batches_excluded_from_timing": args.warmup_batches,
        "data": data_meta,
        "timing": {
            "t_head_seconds": round(t_head_s, 4),
            "head_batches": head_batches,
            "head_peak_vram_mib": round(head_peak_mib, 2),
            "t_full_seconds": round(t_full_s, 4),
            "full_batches": full_batches,
            "full_peak_vram_mib": round(full_peak_mib, 2),
        },
        "projection": projection,
        "notes": [
            "Single-epoch measurement uses full real PAPILA FundusImages resize/augment/DataLoader pipeline.",
            "Classifier training uses localiser crops in WP4; timing assumes identical 384x384 input tensor size.",
            "Do NOT reduce 135 runs unless measured FP32 projection exceeds 60.0 GPU hours.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="WP0 D6 EfficientNet-B0 single-epoch GPU benchmark (PREPARED — requires real PAPILA + T4)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(r"D:\GlaucoTrust\data\raw\papila"),
        help="Path to extracted real PAPILA v2 directory containing FundusImages/ and ClinicalData/.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "amp_fp16"),
        default="fp32",
        help="Precision mode (fp32 is primary per D6/D10; amp_fp16 requires --approve-amp).",
    )
    parser.add_argument(
        "--approve-amp",
        action="store_true",
        help="Explicit human approval flag required before running optional amp_fp16 comparison (D10).",
    )
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip downloading ImageNet weights (disclosed in output JSON).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark output (never write fake/synthetic outputs to reports/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    py_ok, py_ver = check_python_version()
    if not py_ok:
        print(
            f"REFUSED: Master Plan requires Python 3.12.x, got Python {py_ver} ({sys.executable}).",
            file=sys.stderr,
        )
        return 2

    if args.precision == "amp_fp16" and not args.approve_amp:
        print(
            "REFUSED: FP32 is the primary D6 benchmark. AMP (FP16) requires explicit "
            "human approval via --approve-amp (docs/DECISIONS.md D10).",
            file=sys.stderr,
        )
        return 2

    if not args.data_dir.exists() or not any(args.data_dir.rglob("*")):
        print(
            f"REFUSED: Authorized real PAPILA data not found at {args.data_dir}. "
            "Synthetic benchmarking is prohibited (WP0 D6).",
            file=sys.stderr,
        )
        return 2

    result = run_benchmark(args)
    text = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
