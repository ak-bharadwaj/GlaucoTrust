"""Flask application factory implementing Master Plan §7 endpoints & error table."""

from __future__ import annotations

import logging
import secrets
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from flask import Flask, Response, jsonify, request, session
from werkzeug.exceptions import RequestEntityTooLarge

from glaucotrust.contracts.schemas import (
    ALLOWED_ARTIFACT_NAMES,
    CANONICAL_CLASS_ORDER,
    DISCLAIMER,
    BundleValidationError,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    verify_bundle_manifest,
)
from glaucotrust.preprocessing.validation import (
    MAX_FILE_BYTES,
    PREPROCESS_VERSION,
    UploadValidationError,
)
from glaucotrust.services.audit_store import AuditStore, cleanup_expired_artifacts
from glaucotrust.services.stubs import (
    StubArtifactStore,
    StubInferenceService,
    generate_stub_bundle,
)

logger = logging.getLogger("glaucotrust.api")

_UPLOAD_PAGE_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>GlaucoTrust — Research Prototype</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem; color: #1a202c; line-height: 1.5; }}
    .banner {{ background: #fff7ed; border-left: 4px solid #c2410c; padding: 0.75rem 1rem; margin: 1rem 0; font-size: 0.95rem; }}
    .card {{ border: 1px solid #cbd5e1; border-radius: 6px; padding: 1.25rem; margin-top: 1rem; }}
    button {{ background: #0f766e; color: #fff; border: 0; padding: 0.5rem 1.25rem; border-radius: 4px; cursor: pointer; font-weight: 600; }}
    .meta {{ color: #475569; font-size: 0.875rem; }}
  </style>
</head>
<body>
  <h1>GlaucoTrust — Research Prototype ({mode_label})</h1>
  <div class="banner">
    <strong>Disclaimer:</strong> Research prototype; not a clinical diagnosis.
    Grad-CAM heatmaps explain the <em>visual encoder logit only</em>; anatomy features are displayed separately and are not used in the shipped B1 model path because zero-shot segmenter gate G3 failed on PAPILA v2 (D23).
  </div>
  <div class="card">
    <form action="/api/v1/predict" method="post" enctype="multipart/form-data">
      <input type="hidden" name="csrf_token" value="{csrf_token}">
      <label for="image"><strong>Retinal fundus photograph</strong> (JPEG/PNG, &le;10 MB, &ge;512 px shorter side, &le;25 MP):</label><br><br>
      <input id="image" type="file" name="image" accept="image/jpeg,image/png" required>
      <button type="submit">Analyze</button>
    </form>
  </div>
  <p class="meta">
    Single-site, single-camera research dataset (PAPILA v2, Topcon TRC-NW400). No generalisation or clinical claim is supported.
    Uploads are EXIF-stripped and deleted after 24 hours.
  </p>
</body>
</html>
"""


def _error_response(http_status: int, code: str, message: str, request_id: str) -> Response:
    payload = ErrorResponse(
        request_id=request_id,
        error=ErrorDetail(code=code, message=message),  # type: ignore[arg-type]
    ).model_dump(mode="json")
    return jsonify(payload), http_status  # type: ignore[return-value]


def create_app(
    *,
    work_dir: Path | None = None,
    bundle_dir: Path | None = None,
    stub_scenario: str = "auto",
    model_unavailable: bool = False,
    inference_lock: threading.Lock | None = None,
    strict_bundle_startup: bool = False,
    use_real_pipeline: bool = False,
    device: str = "cpu",
) -> Flask:
    """Create the single-process Flask application (debug always off)."""
    app = Flask(__name__)
    app.config["DEBUG"] = False
    app.config["TESTING"] = False
    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_BYTES
    app.config["SECRET_KEY"] = secrets.token_hex(32)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.json.sort_keys = False

    base_dir = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="gt_wp1_"))
    artifact_root = base_dir / "artifacts"
    artifact_store = StubArtifactStore(artifact_root)
    audit_store = AuditStore(base_dir / "audit.sqlite")
    lock = inference_lock if inference_lock is not None else threading.Lock()

    # Enforce 24-hour artifact retention at startup (Master Plan §7 Security).
    cleanup_expired_artifacts(artifact_root, max_age_hours=24.0)

    bundle_loaded = False
    checksums_verified = False
    bundle_version = "0.0.0-stub"
    policy_version = "1.0.0-stub"
    bundle_model_path = "B1"
    health_reason: str | None = None

    if model_unavailable:
        health_reason = "model_unavailable"
    else:
        target_bundle = (
            Path(bundle_dir)
            if bundle_dir is not None
            else generate_stub_bundle(base_dir / "stub_bundle")
        )
        try:
            manifest, policy = verify_bundle_manifest(target_bundle)
            bundle_loaded = True
            checksums_verified = True
            bundle_version = manifest.bundle_version
            policy_version = policy.policy_version
            bundle_model_path = policy.bundle_model_path
        except BundleValidationError as exc:
            health_reason = str(exc)
            if strict_bundle_startup:
                raise

    service: Any
    if use_real_pipeline and bundle_loaded and checksums_verified and bundle_dir is not None:
        from glaucotrust.services.real_pipeline import RealInferenceService

        service = RealInferenceService(Path(bundle_dir), artifact_store, device=device)
    else:
        service = StubInferenceService(
            artifact_store,
            bundle_version=bundle_version,
            bundle_model_path=bundle_model_path,
            scenario=stub_scenario,
        )

    @app.errorhandler(RequestEntityTooLarge)
    def _handle_413(_exc: RequestEntityTooLarge) -> Response:
        req_id = str(uuid.uuid4())
        audit_store.record(
            request_id=req_id,
            bundle_version=bundle_version,
            image_sha256=None,
            status="error",
            error_code="FILE_TOO_LARGE",
        )
        return _error_response(
            413,
            "FILE_TOO_LARGE",
            "Uploaded file exceeds the 10 MB limit.",
            req_id,
        )

    @app.get("/")
    def index() -> Response:
        token = session.setdefault("csrf_token", secrets.token_urlsafe(32))
        mode_label = f"{bundle_model_path} Real Bundle" if (use_real_pipeline and bundle_loaded) else "WP1 Stub"
        html = _UPLOAD_PAGE_TEMPLATE.format(csrf_token=token, mode_label=mode_label)
        resp = Response(html, status=200, mimetype="text/html")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    @app.get("/api/v1/health")
    def health() -> Response:
        ok = bundle_loaded and checksums_verified and not model_unavailable
        payload = HealthResponse(
            status="ok" if ok else "unavailable",
            bundle_loaded=bundle_loaded and not model_unavailable,
            checksums_verified=checksums_verified and not model_unavailable,
            bundle_version=bundle_version if ok else None,
            reason=health_reason,
        ).model_dump(mode="json")
        return jsonify(payload), (200 if ok else 503)  # type: ignore[return-value]

    @app.get("/api/v1/model-info")
    def model_info() -> Response:
        if not (bundle_loaded and checksums_verified and not model_unavailable):
            return _error_response(
                503,
                "MODEL_UNAVAILABLE",
                "Model bundle is not loaded or failed integrity checks.",
                str(uuid.uuid4()),
            )
        payload = ModelInfoResponse(
            bundle_version=bundle_version,
            preprocess_version=PREPROCESS_VERSION,
            policy_version=policy_version,
            class_order=list(CANONICAL_CLASS_ORDER),  # type: ignore[arg-type]
            bundle_model_path=bundle_model_path,  # type: ignore[arg-type]
            is_stub=(bundle_dir is None),
            disclaimer=DISCLAIMER,
        ).model_dump(mode="json")
        return jsonify(payload), 200  # type: ignore[return-value]

    @app.post("/api/v1/predict")
    def predict() -> Response:
        req_id = str(uuid.uuid4())
        t0 = time.perf_counter()

        # 1) Reject cross-origin browser POSTs even when NO session cookie exists.
        origin = request.headers.get("Origin")
        referer = request.headers.get("Referer")
        sec_fetch_site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
        sec_fetch_mode = (request.headers.get("Sec-Fetch-Mode") or "").strip().lower()
        request_host = request.host.lower()

        if sec_fetch_site == "cross-site":
            return _error_response(
                403,
                "CSRF_FAILED",
                "Cross-origin POST requests are forbidden.",
                req_id,
            )
        if origin is not None:
            origin_stripped = origin.strip().lower()
            origin_host = urlparse(origin_stripped).netloc.lower()
            if origin_stripped in ("", "null") or origin_host != request_host:
                return _error_response(
                    403,
                    "CSRF_FAILED",
                    "Cross-origin POST requests are forbidden.",
                    req_id,
                )
        elif referer is not None:
            referer_host = urlparse(referer.strip().lower()).netloc.lower()
            if not referer_host or referer_host != request_host:
                return _error_response(
                    403,
                    "CSRF_FAILED",
                    "Cross-origin POST requests are forbidden.",
                    req_id,
                )

        # 2) Require a valid CSRF token for all browser form posts (even without session cookie).
        try:
            has_form_csrf = "csrf_token" in request.form
        except RequestEntityTooLarge:
            return _handle_413(RequestEntityTooLarge())
        is_browser_form = (
            "csrf_token" in session
            or origin is not None
            or referer is not None
            or bool(sec_fetch_site)
            or sec_fetch_mode == "navigate"
            or has_form_csrf
        )
        if is_browser_form:
            submitted = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
            expected = session.get("csrf_token")
            if not submitted or not expected or not secrets.compare_digest(str(submitted), str(expected)):
                return _error_response(
                    403,
                    "CSRF_FAILED",
                    "Missing or invalid CSRF token for browser form submission.",
                    req_id,
                )

        if not (bundle_loaded and checksums_verified and not model_unavailable):
            audit_store.record(
                request_id=req_id,
                bundle_version=bundle_version,
                image_sha256=None,
                status="error",
                error_code="MODEL_UNAVAILABLE",
            )
            return _error_response(
                503,
                "MODEL_UNAVAILABLE",
                "Model bundle is unavailable.",
                req_id,
            )

        if not lock.acquire(blocking=False):
            audit_store.record(
                request_id=req_id,
                bundle_version=bundle_version,
                image_sha256=None,
                status="error",
                error_code="BUSY",
            )
            return _error_response(
                503,
                "BUSY",
                "Another inference request is currently in progress.",
                req_id,
            )

        try:
            # Enforce 24-hour retention on active requests inside the single-flight lock.
            cleanup_expired_artifacts(artifact_root, max_age_hours=24.0)
            upload_file = request.files.get("image")
            if upload_file is None:
                audit_store.record(
                    request_id=req_id,
                    bundle_version=bundle_version,
                    image_sha256=None,
                    status="error",
                    error_code="INVALID_IMAGE",
                )
                return _error_response(
                    400,
                    "INVALID_IMAGE",
                    "Missing required form field 'image'.",
                    req_id,
                )

            # Never log original filenames or image bytes (Master Plan §7 Security).
            raw_bytes = upload_file.read()
            result, sha256_hex = service.predict(raw_bytes, request_id=req_id)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            probs_dict: dict[str, float] | None = None
            path_val: str | None = None
            if result.prediction is not None:
                probs_dict = dict(result.prediction.probabilities)
                path_val = result.prediction.path

            audit_store.record(
                request_id=req_id,
                bundle_version=bundle_version,
                image_sha256=sha256_hex,
                status=result.status,
                quality=result.quality.model_dump(mode="json"),
                anatomy=result.anatomy.model_dump(mode="json"),
                probs=probs_dict,
                path=path_val,
                review_status=result.referral.status,
                latency_ms=latency_ms,
                error_code=None,
            )
            logger.info("predict request_id=%s status=%s latency_ms=%.2f", req_id, result.status, latency_ms)
            body: dict[str, Any] = result.model_dump(mode="json", by_alias=True)
            resp = jsonify(body)
            resp.headers["X-Content-Type-Options"] = "nosniff"
            return resp, 200  # type: ignore[return-value]
        except RequestEntityTooLarge:
            raise
        except UploadValidationError as exc:
            audit_store.record(
                request_id=req_id,
                bundle_version=bundle_version,
                image_sha256=None,
                status="error",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error_code=exc.code,
            )
            return _error_response(exc.http_status, exc.code, exc.message, req_id)
        except Exception:
            # Never expose tracebacks or internal paths in API responses.
            logger.exception("predict internal failure request_id=%s", req_id)
            audit_store.record(
                request_id=req_id,
                bundle_version=bundle_version,
                image_sha256=None,
                status="error",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                error_code="INTERNAL",
            )
            return _error_response(
                500,
                "INTERNAL",
                "An unexpected internal error occurred.",
                req_id,
            )
        finally:
            lock.release()

    @app.get("/api/v1/results/<request_id>/artifacts/<name>")
    def get_artifact(request_id: str, name: str) -> Response:
        if name not in ALLOWED_ARTIFACT_NAMES:
            return _error_response(
                404,
                "NOT_FOUND",
                "Artifact name is not allowed or does not exist.",
                request_id,
            )
        data = artifact_store.load(request_id, name)
        if data is None:
            return _error_response(
                404,
                "NOT_FOUND",
                "Artifact not found.",
                request_id,
            )
        resp = Response(data, status=200, mimetype="image/png")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    return app
