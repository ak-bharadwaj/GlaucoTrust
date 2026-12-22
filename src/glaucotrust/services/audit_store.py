"""SQLite audit table & 24-hour artifact cleanup (Master Plan §7 lines 187 & 189)."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PREDICTIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    bundle_version TEXT NOT NULL,
    image_sha256 TEXT,
    status TEXT NOT NULL,
    quality_json TEXT,
    anatomy_json TEXT,
    probs_json TEXT,
    path TEXT,
    review_status TEXT,
    latency_ms REAL,
    error_code TEXT
);
"""


class AuditStore:
    """Append-only SQLite audit log matching Master Plan §7 line 187 columns verbatim."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(PREDICTIONS_TABLE_SQL)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def record(
        self,
        *,
        request_id: str,
        bundle_version: str,
        image_sha256: str | None,
        status: str,
        quality: dict[str, Any] | None = None,
        anatomy: dict[str, Any] | None = None,
        probs: dict[str, float] | None = None,
        path: str | None = None,
        review_status: str | None = None,
        latency_ms: float | None = None,
        error_code: str | None = None,
    ) -> None:
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    request_id, created_at, bundle_version, image_sha256,
                    status, quality_json, anatomy_json, probs_json,
                    path, review_status, latency_ms, error_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    created_at,
                    bundle_version,
                    image_sha256,
                    status,
                    json.dumps(quality) if quality is not None else None,
                    json.dumps(anatomy) if anatomy is not None else None,
                    json.dumps(probs) if probs is not None else None,
                    path,
                    review_status,
                    latency_ms,
                    error_code,
                ),
            )
            conn.commit()

    def fetch_one(self, request_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM predictions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return dict(row) if row is not None else None


def cleanup_expired_artifacts(artifact_root: Path, *, max_age_hours: float = 24.0) -> int:
    """Delete generated artifact/upload files older than max_age_hours (Master Plan §7)."""
    if not artifact_root.exists():
        return 0
    cutoff = time.time() - max_age_hours * 3600.0
    removed = 0
    for path in sorted(artifact_root.rglob("*"), reverse=True):
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink()
            removed += 1
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return removed
