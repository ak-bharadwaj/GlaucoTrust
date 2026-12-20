"""Verify GlaucoTrust Python 3.12 isolated environment and Tesla T4 GPU (v2).

Enforces Python 3.12 inside the isolated uv virtualenv (refuses Python 3.13!).
Verifies:
- Exact Python 3.12.x inside /opt/glaucotrust-py312
- All 15 Master Plan §8 packages import / run
- ONLY opencv-python-headless is installed (opencv-python is absent)
- pytorch-grad-cam (GradCAM + show_cam_on_image) and OpenCV image preprocessing work
  on CPU & Tesla T4 CUDA (using a tiny synthetic Conv2d test module — NOT a project model,
  NO downloads, NO training)
- CUDA tensor matmul, AMP FP16 Conv2d fwd/bwd, and torchvision.ops.nms on Tesla T4
"""

from __future__ import annotations

import importlib
import importlib.metadata as meta
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Hard interpreter guard: NEVER silently run under Python 3.13 or system Python.
if sys.version_info[:2] != (3, 12):
    raise SystemExit(
        f"ERROR: GlaucoTrust requires Python 3.12.x, refusing to run under "
        f"{platform.python_version()} ({sys.executable})"
    )
if sys.prefix == sys.base_prefix:
    raise SystemExit(
        f"ERROR: Refusing to run outside isolated virtualenv (prefix={sys.prefix}, executable={sys.executable})"
    )

REQUIRED_PACKAGES = [
    ("torch", "torch", "torch"),
    ("torchvision", "torchvision", "torchvision"),
    ("timm", "timm", "timm"),
    ("segmentation-models-pytorch", "segmentation_models_pytorch", "segmentation-models-pytorch"),
    ("OpenCV (headless)", "cv2", "opencv-python-headless"),
    ("Pillow", "PIL", "pillow"),
    ("NumPy", "numpy", "numpy"),
    ("scikit-learn", "sklearn", "scikit-learn"),
    ("imagehash", "imagehash", "imagehash"),
    ("safetensors", "safetensors", "safetensors"),
    ("pydantic", "pydantic", "pydantic"),
    ("Flask", "flask", "flask"),
    ("pytorch-grad-cam", "pytorch_grad_cam", "grad-cam"),
    ("pytest", "pytest", "pytest"),
    ("ruff", None, "ruff"),
]


def get_version(dist_name: str) -> str | None:
    try:
        return meta.version(dist_name)
    except meta.PackageNotFoundError:
        return None


def main() -> int:
    out_dir = Path(os.environ.get("GLAUCOTRUST_OUT_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "version_short": platform.python_version(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "in_virtualenv": sys.prefix != sys.base_prefix,
            "matches_3_12": sys.version_info[:2] == (3, 12),
        },
        "platform": platform.platform(),
        "opencv_audit": {},
        "packages": {},
        "smoke_tests": {},
        "gpu": {},
        "all_runtime_checks_passed": False,
        "uv_pip_check_exit_code": None,
        "uv_pip_check_output": None,
    }

    # Check OpenCV distribution hygiene
    ocv_gui_ver = get_version("opencv-python")
    ocv_headless_ver = get_version("opencv-python-headless")
    ocv_contrib_ver = get_version("opencv-contrib-python")
    ocv_contrib_hl_ver = get_version("opencv-contrib-python-headless")
    report["opencv_audit"] = {
        "opencv-python": ocv_gui_ver,
        "opencv-python-headless": ocv_headless_ver,
        "opencv-contrib-python": ocv_contrib_ver,
        "opencv-contrib-python-headless": ocv_contrib_hl_ver,
        "headless_only_ok": (
            ocv_headless_ver is not None
            and ocv_gui_ver is None
            and ocv_contrib_ver is None
            and ocv_contrib_hl_ver is None
        ),
    }
    print("=== OpenCV Distribution Check ===")
    print(json.dumps(report["opencv_audit"], indent=2))

    # Capture uv pip check status if written by setup script
    pip_check_file = out_dir / "uv_pip_check.txt"
    pip_check_rc_file = out_dir / "uv_pip_check_exit_code.txt"
    if pip_check_file.exists():
        report["uv_pip_check_output"] = pip_check_file.read_text(encoding="utf-8").strip()
    if pip_check_rc_file.exists():
        report["uv_pip_check_exit_code"] = int(pip_check_rc_file.read_text(encoding="utf-8").strip())

    import_failures = []
    print("\n=== Package Imports & Exact Versions ===")
    for label, mod_name, dist_name in REQUIRED_PACKAGES:
        dist_ver = get_version(dist_name)
        entry = {
            "distribution": dist_name,
            "import_name": mod_name,
            "version": dist_ver,
            "import_ok": False,
            "error": None,
        }
        if mod_name is None:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "ruff", "--version"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                )
                entry["import_ok"] = True
                entry["cli_version"] = proc.stdout.strip()
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                import_failures.append(label)
        else:
            try:
                mod = importlib.import_module(mod_name)
                entry["import_ok"] = True
                # Avoid Flask.__version__ deprecation warning
                entry["module_version"] = dist_ver if dist_name == "flask" else getattr(mod, "__version__", None)
                entry["module_file"] = getattr(mod, "__file__", None)
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                import_failures.append(label)
        report["packages"][label] = entry
        status = "OK" if entry["import_ok"] else "FAIL"
        print(f"  [{status}] {label:28s} dist={dist_name}=={dist_ver} import={mod_name} err={entry['error']}")

    print("\n=== Lightweight Compatibility Smoke Tests (No Training / No Downloads) ===")
    smoke_failures = []

    def run_smoke(name: str, fn) -> None:
        try:
            detail = fn()
            report["smoke_tests"][name] = {"ok": True, "detail": detail}
            print(f"  [OK] {name}: {detail}")
        except Exception as exc:  # noqa: BLE001
            report["smoke_tests"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            smoke_failures.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")

    def test_cv2_preprocessing_and_imagehash():
        import cv2
        import imagehash
        import numpy as np
        from PIL import Image

        arr = np.zeros((128, 128, 3), dtype=np.uint8)
        cv2.circle(arr, (64, 64), 32, (200, 120, 80), -1)
        resized = cv2.resize(arr, (64, 64), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        ok, buf = cv2.imencode(".png", resized)
        assert ok
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (64, 64, 3)
        img = Image.fromarray(resized)
        ph = str(imagehash.phash(img))
        build_gui = [
            line.strip()
            for line in cv2.getBuildInformation().splitlines()
            if "GUI:" in line or "GTK" in line or "QT" in line
        ]
        return (
            f"numpy={np.__version__}, cv2={cv2.__version__}, lap_var={lap_var:.2f}, "
            f"png_roundtrip={decoded.shape}, phash={ph}, gui_flags={build_gui[:4]}"
        )

    def test_gradcam_end_to_end_cuda():
        import numpy as np
        import torch
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # Tiny synthetic CNN layer stack (NOT a project architecture, zero training)
        net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 8, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(8, 3),
        ).to(device).eval()
        inp = torch.randn(1, 3, 64, 64, device=device)
        with GradCAM(model=net, target_layers=[net[2]]) as cam:
            grayscale_cam = cam(input_tensor=inp, targets=[ClassifierOutputTarget(1)])[0]
        rgb = np.ascontiguousarray(np.full((64, 64, 3), 0.5, dtype=np.float32))
        overlay = show_cam_on_image(rgb, np.ascontiguousarray(grayscale_cam), use_rgb=True)
        assert overlay.shape == (64, 64, 3) and overlay.dtype == np.uint8
        return f"device={device}, cam_shape={grayscale_cam.shape}, overlay={overlay.shape}/{overlay.dtype}"

    def test_safetensors():
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "probe.safetensors"
            t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            save_file({"t": t}, str(p))
            loaded = load_file(str(p))["t"]
            assert torch.equal(t, loaded)
        return "save/load round-trip identical"

    def test_sklearn():
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(0)
        x = rng.normal(size=(30, 4))
        y = np.array([0, 1, 2] * 10)
        clf = LogisticRegression(max_iter=200).fit(x, y)
        return f"LogReg classes={clf.classes_.tolist()}"

    def test_pydantic_flask():
        from flask import Flask
        from pydantic import BaseModel

        class Resp(BaseModel):
            status: str

        app = Flask(__name__)

        @app.get("/health")
        def health():
            return Resp(status="ok").model_dump()

        resp = app.test_client().get("/health")
        assert resp.status_code == 200 and resp.get_json() == {"status": "ok"}
        return "Flask test_client + Pydantic v2 OK"

    def test_pytest_cli():
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return proc.stdout.strip()

    run_smoke("cv2_preprocessing_and_imagehash", test_cv2_preprocessing_and_imagehash)
    run_smoke("gradcam_end_to_end_cuda", test_gradcam_end_to_end_cuda)
    run_smoke("safetensors_roundtrip", test_safetensors)
    run_smoke("sklearn_smoke", test_sklearn)
    run_smoke("pydantic_flask_smoke", test_pydantic_flask)
    run_smoke("pytest_cli", test_pytest_cli)

    print("\n=== GPU & CUDA Verification ===")
    gpu_ok = False
    try:
        import torch
        import torchvision

        cuda_avail = torch.cuda.is_available()
        gpu_info: dict = {
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "torch_cuda_build": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cuda_available": cuda_avail,
            "device_count": torch.cuda.device_count() if cuda_avail else 0,
            "devices": [],
        }
        if cuda_avail:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpu_info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "compute_capability": f"{props.major}.{props.minor}",
                        "total_memory_gib": round(props.total_memory / (1024**3), 2),
                        "total_memory_bytes": props.total_memory,
                        "multi_processor_count": props.multi_processor_count,
                    }
                )

            device = torch.device("cuda:0")
            torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            a = torch.randn(4096, 4096, device=device, dtype=torch.float32)
            b = torch.randn(4096, 4096, device=device, dtype=torch.float32)
            c = torch.matmul(a, b)
            torch.cuda.synchronize(device)
            matmul_ms = round((time.perf_counter() - t0) * 1000, 2)

            t1 = time.perf_counter()
            x = torch.randn(4, 3, 256, 256, device=device)
            conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y = conv(x)
                loss = y.square().mean()
            loss.backward()
            torch.cuda.synchronize(device)
            conv_ms = round((time.perf_counter() - t1) * 1000, 2)

            boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]], device=device)
            scores = torch.tensor([0.9, 0.8], device=device)
            keep = torchvision.ops.nms(boxes, scores, iou_threshold=0.5)
            torch.cuda.synchronize(device)

            gpu_info["compute_tests"] = {
                "device_tested": torch.cuda.get_device_name(0),
                "matmul_4096_fp32_shape": list(c.shape),
                "matmul_4096_fp32_ms": matmul_ms,
                "conv2d_amp_fp16_loss": round(float(loss.item()), 6),
                "conv2d_amp_fp16_ms": conv_ms,
                "torchvision_cuda_nms_keep": keep.cpu().tolist(),
                "cuda_finite": bool(torch.isfinite(c).all().item() and torch.isfinite(loss).item()),
                "peak_memory_allocated_gib": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
                "peak_memory_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3),
            }
            gpu_ok = bool(gpu_info["compute_tests"]["cuda_finite"])
        report["gpu"] = gpu_info
        print(json.dumps(gpu_info, indent=2))
    except Exception as exc:  # noqa: BLE001
        report["gpu"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"GPU verification FAILED: {type(exc).__name__}: {exc}")

    base_check = {}
    for base_bin in ("/usr/bin/python3",):
        if Path(base_bin).exists():
            proc = subprocess.run([base_bin, "--version"], capture_output=True, text=True, check=False)
            base_check[base_bin] = proc.stdout.strip() or proc.stderr.strip()
    report["base_python_check"] = base_check

    spec_path = (
        Path.home()
        / ".local"
        / "share"
        / "jupyter"
        / "kernels"
        / os.environ.get("GLAUCOTRUST_KERNEL_NAME", "glaucotrust-py312")
        / "kernel.json"
    )
    if spec_path.exists():
        report["kernelspec"] = {
            "path": str(spec_path),
            "contents": json.loads(spec_path.read_text(encoding="utf-8")),
        }
    else:
        report["kernelspec"] = {"path": str(spec_path), "exists": False}

    report["all_runtime_checks_passed"] = (
        report["python"]["matches_3_12"]
        and report["python"]["in_virtualenv"]
        and report["opencv_audit"]["headless_only_ok"]
        and len(import_failures) == 0
        and len(smoke_failures) == 0
        and gpu_ok
    )

    out_json = out_dir / "env_verification_py312.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nVerification JSON written to: {out_json}")
    print(f"ALL RUNTIME CHECKS PASSED: {report['all_runtime_checks_passed']}")
    return 0 if report["all_runtime_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
