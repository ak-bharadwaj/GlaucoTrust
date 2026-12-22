"""Integration tests for WP1 stub pipeline, SQLite audit schema, and artifact retention."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

from glaucotrust.services import (
    AuditStore,
    StubArtifactStore,
    StubInferenceService,
    cleanup_expired_artifacts,
)
from tests.fixtures.synthetic import make_png_bytes

EXPECTED_COLUMNS = [
    "request_id",
    "created_at",
    "bundle_version",
    "image_sha256",
    "status",
    "quality_json",
    "anatomy_json",
    "probs_json",
    "path",
    "review_status",
    "latency_ms",
    "error_code",
]


def test_stub_pipeline_and_audit_table_columns(tmp_path: Path) -> None:
    store = StubArtifactStore(tmp_path / "artifacts")
    audit = AuditStore(tmp_path / "audit.sqlite")
    svc = StubInferenceService(store, bundle_version="0.0.0-stub", scenario="auto")

    resp, sha = svc.predict(make_png_bytes(512, 512), request_id="req-001")
    assert resp.status == "completed"
    assert resp.referral.status == "auto"
    assert resp.prediction is not None
    assert resp.prediction.pred_class == "healthy"
    assert set(resp.artifacts.keys()) == {"disc", "cup", "spread", "gradcam"}

    audit.record(
        request_id=resp.request_id,
        bundle_version=resp.bundle_version,
        image_sha256=sha,
        status=resp.status,
        quality=resp.quality.model_dump(mode="json"),
        anatomy=resp.anatomy.model_dump(mode="json"),
        probs=dict(resp.prediction.probabilities),
        path=resp.prediction.path,
        review_status=resp.referral.status,
        latency_ms=12.3,
    )

    with sqlite3.connect(str(tmp_path / "audit.sqlite")) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(predictions)").fetchall()]
    assert cols == EXPECTED_COLUMNS

    row = audit.fetch_one("req-001")
    assert row is not None
    assert row["status"] == "completed"
    assert row["review_status"] == "auto"
    assert row["image_sha256"] == sha


def test_cleanup_expired_artifacts_deletes_only_old_files(tmp_path: Path) -> None:
    art_root = tmp_path / "artifacts"
    old_dir = art_root / "old-req"
    new_dir = art_root / "new-req"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    old_file = old_dir / "disc.png"
    new_file = new_dir / "disc.png"
    old_file.write_bytes(b"old")
    new_file.write_bytes(b"new")

    old_ts = time.time() - 25 * 3600
    os.utime(old_file, (old_ts, old_ts))

    removed = cleanup_expired_artifacts(art_root, max_age_hours=24.0)
    assert removed == 1
    assert not old_file.exists()
    assert new_file.exists()
