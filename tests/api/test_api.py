"""API contract tests covering every row of Master Plan §7 endpoints and error table."""

from __future__ import annotations

import hashlib
import io
import json
import threading
from pathlib import Path

from glaucotrust.api import create_app
from glaucotrust.contracts import PredictResponse
from tests.fixtures.synthetic import make_jpeg_with_exif_bytes, make_png_bytes


def _post_image(client, raw_bytes: bytes, filename: str = "upload.png"):
    return client.post(
        "/api/v1/predict",
        data={"image": (io.BytesIO(raw_bytes), filename)},
        content_type="multipart/form-data",
    )


def test_index_health_and_model_info(tmp_path: Path) -> None:
    app = create_app(work_dir=tmp_path)
    assert app.config["DEBUG"] is False
    client = app.test_client()

    idx = client.get("/")
    assert idx.status_code == 200
    assert b"not a clinical diagnosis" in idx.data
    assert b"csrf_token" in idx.data
    assert idx.headers["X-Content-Type-Options"] == "nosniff"

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    info = client.get("/api/v1/model-info")
    assert info.status_code == 200
    body = info.get_json()
    assert body["class_order"] == ["healthy", "glaucoma", "suspect"]
    assert body["is_stub"] is True


def test_predict_completed_auto_and_artifacts(tmp_path: Path) -> None:
    app = create_app(work_dir=tmp_path, stub_scenario="auto")
    client = app.test_client()
    r = _post_image(client, make_jpeg_with_exif_bytes(512, 512))
    assert r.status_code == 200
    data = r.get_json()
    validated = PredictResponse.model_validate(data)
    assert validated.status == "completed"
    assert validated.referral.status == "auto"
    assert validated.prediction is not None
    assert validated.prediction.pred_class == "healthy"
    assert list(data["prediction"]["probabilities"].keys()) == ["healthy", "glaucoma", "suspect"]

    # Every allowed artifact serves lossless PNG with nosniff + no-store
    for name in ("disc", "cup", "spread", "gradcam"):
        art = client.get(data["artifacts"][name])
        assert art.status_code == 200
        assert art.mimetype == "image/png"
        assert art.data.startswith(b"\x89PNG\r\n\x1a\n")
        assert art.headers["X-Content-Type-Options"] == "nosniff"
        assert art.headers["Cache-Control"] == "no-store"

    # Disallowed artifact name -> 404
    bad_art = client.get(f"/api/v1/results/{data['request_id']}/artifacts/original")
    assert bad_art.status_code == 404


def test_predict_referral_quality_review_and_anatomy_fallback(tmp_path: Path) -> None:
    from glaucotrust.services.stubs import generate_stub_bundle

    m2_bundle = generate_stub_bundle(tmp_path / "m2_bundle", bundle_model_path="M2")
    for scenario, expected_reason, expected_path in (
        ("low_confidence", "low_confidence", "fusion"),
        ("quality_review", "quality_review", "fusion"),
        ("anatomy_unavailable", "anatomy_unavailable", "visual_only_fallback"),
    ):
        app = create_app(
            work_dir=tmp_path / scenario,
            bundle_dir=m2_bundle,
            stub_scenario=scenario,
        )
        client = app.test_client()
        r = _post_image(client, make_png_bytes(512, 512))
        assert r.status_code == 200
        body = r.get_json()
        PredictResponse.model_validate(body)
        assert body["status"] == "completed"
        assert body["referral"]["status"] == "review"
        assert expected_reason in body["referral"]["reasons"]
        assert body["prediction"]["path"] == expected_path


def test_predict_localization_failure_and_quality_reject(tmp_path: Path) -> None:
    # Localisation failure: HTTP 200, completed, prediction null, top-level referral review (forced)
    app_loc = create_app(work_dir=tmp_path / "loc", stub_scenario="localization_failed")
    r_loc = _post_image(app_loc.test_client(), make_png_bytes(512, 512))
    assert r_loc.status_code == 200
    body_loc = r_loc.get_json()
    PredictResponse.model_validate(body_loc)
    assert body_loc["status"] == "completed"
    assert body_loc["prediction"] is None
    assert body_loc["localization"]["status"] == "failed"
    assert body_loc["referral"] == {
        "status": "review",
        "reasons": ["localization_failed"],
        "forced": True,
    }
    assert body_loc["artifacts"] == {}

    # Near-black quality reject: HTTP 200, rejected_quality, prediction null, forced referral
    app_q = create_app(work_dir=tmp_path / "q")
    r_dark = _post_image(app_q.test_client(), make_png_bytes(512, 512, fill=2))
    assert r_dark.status_code == 200
    body_dark = r_dark.get_json()
    PredictResponse.model_validate(body_dark)
    assert body_dark["status"] == "rejected_quality"
    assert body_dark["prediction"] is None
    assert body_dark["referral"]["status"] == "review"
    assert body_dark["referral"]["forced"] is True

    # Near-white quality reject
    r_bright = _post_image(app_q.test_client(), make_png_bytes(512, 512, fill=253))
    assert r_bright.status_code == 200
    assert r_bright.get_json()["status"] == "rejected_quality"


def test_error_table_rows_400_413_415_422_503_500(tmp_path: Path) -> None:
    app = create_app(work_dir=tmp_path / "err")
    client = app.test_client()

    # 400 missing file
    r_missing = client.post("/api/v1/predict", data={}, content_type="multipart/form-data")
    assert r_missing.status_code == 400
    assert r_missing.get_json()["error"]["code"] == "INVALID_IMAGE"

    # 400 corrupt image
    r_corrupt = _post_image(client, b"\x89PNG\r\n\x1a\nbroken")
    assert r_corrupt.status_code == 400
    assert r_corrupt.get_json()["error"]["code"] == "INVALID_IMAGE"

    # 413 over 10 MB
    r_big = _post_image(client, b"\x89PNG\r\n\x1a\n" + b"0" * (10 * 1024 * 1024 + 10))
    assert r_big.status_code == 413
    assert r_big.get_json()["error"]["code"] == "FILE_TOO_LARGE"

    # 415 unsupported type
    r_type = _post_image(client, b"NOT_AN_IMAGE", filename="fake.jpg")
    assert r_type.status_code == 415
    assert r_type.get_json()["error"]["code"] == "UNSUPPORTED_TYPE"

    # 422 undersized (<512 px)
    r_small = _post_image(client, make_png_bytes(256, 512))
    assert r_small.status_code == 422
    assert r_small.get_json()["error"]["code"] == "BAD_DIMENSIONS"

    # 503 BUSY (lock held)
    held_lock = threading.Lock()
    held_lock.acquire()
    app_busy = create_app(work_dir=tmp_path / "busy", inference_lock=held_lock)
    r_busy = _post_image(app_busy.test_client(), make_png_bytes(512, 512))
    held_lock.release()
    assert r_busy.status_code == 503
    assert r_busy.get_json()["error"]["code"] == "BUSY"

    # 503 MODEL_UNAVAILABLE (health + predict)
    app_unavail = create_app(work_dir=tmp_path / "unavail", model_unavailable=True)
    c_unavail = app_unavail.test_client()
    assert c_unavail.get("/api/v1/health").status_code == 503
    r_unavail = _post_image(c_unavail, make_png_bytes(512, 512))
    assert r_unavail.status_code == 503
    assert r_unavail.get_json()["error"]["code"] == "MODEL_UNAVAILABLE"

    # 500 INTERNAL with NO traceback exposed
    app_500 = create_app(work_dir=tmp_path / "e500", stub_scenario="raise_internal")
    r_500 = _post_image(app_500.test_client(), make_png_bytes(512, 512))
    assert r_500.status_code == 500
    body_500 = r_500.get_json()
    assert body_500["error"]["code"] == "INTERNAL"
    assert "Traceback" not in json.dumps(body_500)
    assert "Simulated internal error" not in json.dumps(body_500)


def test_bad_bundle_checksum_fails_health_and_strict_startup(tmp_path: Path) -> None:
    bdir = tmp_path / "bad_bundle"
    bdir.mkdir()
    policy_path = Path(__file__).resolve().parents[2] / "configs" / "policy.stub.yaml"
    pbytes = policy_path.read_bytes()
    bundle_files = {
        "localizer.safetensors": b"fake-loc",
        "segmenter.safetensors": b"fake-seg",
        "classifier.safetensors": b"fake-cls",
        "fusion.json": b"{}",
        "calibration.json": b"{}",
        "policy.yaml": pbytes,
    }
    checksums: dict[str, str] = {}
    for name, payload in bundle_files.items():
        (bdir / name).write_bytes(payload)
        checksums[name] = hashlib.sha256(payload).hexdigest().upper()
    checksums["policy.yaml"] = hashlib.sha256(b"wrong").hexdigest().upper()
    manifest = {
        "bundle_version": "0.1.0",
        "preprocess_version": "wp1-stub-1.0.0",
        "commit": "abc",
        "data_hash": "dh",
        "fold_hash": "fh",
        "class_order": ["healthy", "glaucoma", "suspect"],
        "checksums": checksums,
    }
    (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Non-strict mode marks /health 503
    app = create_app(work_dir=tmp_path / "app_bad", bundle_dir=bdir)
    assert app.test_client().get("/api/v1/health").status_code == 503

    # Strict startup raises immediately
    import pytest

    with pytest.raises(ValueError, match="Checksum mismatch"):
        create_app(work_dir=tmp_path / "app_strict", bundle_dir=bdir, strict_bundle_startup=True)


def test_csrf_enforced_when_browser_session_exists(tmp_path: Path) -> None:
    import re

    app = create_app(work_dir=tmp_path / "csrf")
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    m = re.search(rb'name="csrf_token" value="([^"]+)"', page.data)
    assert m is not None
    token = m.group(1).decode("ascii")

    # Missing CSRF token rejected when session cookie is active
    r_bad = client.post(
        "/api/v1/predict",
        data={"image": (io.BytesIO(make_png_bytes(512, 512)), "upload.png")},
        content_type="multipart/form-data",
    )
    assert r_bad.status_code == 403
    assert r_bad.get_json()["error"]["code"] == "CSRF_FAILED"

    # Valid CSRF token accepted
    r_ok = client.post(
        "/api/v1/predict",
        data={
            "csrf_token": token,
            "image": (io.BytesIO(make_png_bytes(512, 512)), "upload.png"),
        },
        content_type="multipart/form-data",
    )
    assert r_ok.status_code == 200


def test_csrf_rejects_cross_origin_and_browser_posts_without_session(tmp_path: Path) -> None:
    """Regression test (fails on a46bb38): cross-origin & tokenless browser POSTs return 403."""
    app = create_app(work_dir=tmp_path / "csrf_xorigin")
    client = app.test_client()

    for headers in (
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Referer": "https://evil.example/form"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-origin"},
        {"Sec-Fetch-Mode": "navigate"},
    ):
        resp = client.post(
            "/api/v1/predict",
            data={"image": (io.BytesIO(make_png_bytes(512, 512)), "upload.png")},
            content_type="multipart/form-data",
            headers=headers,
        )
        assert resp.status_code == 403, f"Expected 403 for headers={headers}, got {resp.status_code}"
        assert resp.get_json()["error"]["code"] == "CSRF_FAILED"


def test_health_requires_verify_bundle_manifest_to_run_and_pass(
    tmp_path: Path, monkeypatch
) -> None:
    """Regression test (fails on a46bb38): stub mode must call verify_bundle_manifest."""
    import glaucotrust.api.app as api_mod

    calls: list[Path] = []
    real_verify = api_mod.verify_bundle_manifest

    def _spy(bundle_dir: Path):
        calls.append(Path(bundle_dir))
        return real_verify(bundle_dir)

    monkeypatch.setattr(api_mod, "verify_bundle_manifest", _spy)
    app = create_app(work_dir=tmp_path / "spy_ok")
    assert len(calls) == 1
    health = app.test_client().get("/api/v1/health")
    assert health.status_code == 200
    assert health.get_json()["bundle_loaded"] is True
    assert health.get_json()["checksums_verified"] is True

    # If verification fails, health MUST NOT report bundle_loaded or checksums_verified.
    def _boom(_bundle_dir: Path):
        from glaucotrust.contracts import BundleValidationError

        raise BundleValidationError("forced verification failure")

    monkeypatch.setattr(api_mod, "verify_bundle_manifest", _boom)
    app_bad = create_app(work_dir=tmp_path / "spy_bad")
    bad_health = app_bad.test_client().get("/api/v1/health")
    assert bad_health.status_code == 503
    bad_body = bad_health.get_json()
    assert bad_body["bundle_loaded"] is False
    assert bad_body["checksums_verified"] is False


def test_app_runs_24h_artifact_cleanup(tmp_path: Path) -> None:
    """Regression test (fails on a46bb38): running app deletes >24h artifacts."""
    import os
    import time

    art_dir = tmp_path / "cleanup" / "artifacts" / "old-req"
    art_dir.mkdir(parents=True)
    stale_startup = art_dir / "disc.png"
    stale_startup.write_bytes(b"stale")
    old_ts = time.time() - 25 * 3600
    os.utime(stale_startup, (old_ts, old_ts))

    app = create_app(work_dir=tmp_path / "cleanup")
    assert not stale_startup.exists()

    # Also verify cleanup runs while app is alive (on /api/v1/predict).
    art_dir2 = tmp_path / "cleanup" / "artifacts" / "old-req-2"
    art_dir2.mkdir(parents=True)
    stale_runtime = art_dir2 / "cup.png"
    stale_runtime.write_bytes(b"stale2")
    os.utime(stale_runtime, (old_ts, old_ts))
    resp = _post_image(app.test_client(), make_png_bytes(512, 512))
    assert resp.status_code == 200
    assert not stale_runtime.exists()


def test_b1_bundle_uses_visual_only_stub_path(tmp_path: Path) -> None:
    """Regression test (fails on a46bb38): bundle_model_path B1 must return path 'visual_only'."""
    app = create_app(work_dir=tmp_path / "b1_path")
    client = app.test_client()
    info = client.get("/api/v1/model-info").get_json()
    assert info["bundle_model_path"] == "B1"
    resp = _post_image(client, make_png_bytes(512, 512))
    assert resp.status_code == 200
    body = resp.get_json()
    PredictResponse.model_validate(body)
    assert body["prediction"]["path"] == "visual_only"
