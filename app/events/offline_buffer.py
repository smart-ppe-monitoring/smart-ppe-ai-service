"""
SQLite offline buffer — lưu sự kiện vi phạm khi mất kết nối tới Backend/Kafka.
Khi kết nối phục hồi, dùng http_publisher.publish_batch() để nạp lại.
"""

import contextlib
import json
import os
import sqlite3
import logging
import threading
from pathlib import Path
from app.constants import OFFLINE_BUFFER_DB, OFFLINE_BUFFER_BATCH_SIZE
from app.schemas.violation_event import ViolationEvent

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(os.getenv("OFFLINE_BUFFER_DB", OFFLINE_BUFFER_DB))
DB_PATH = _DEFAULT_DB_PATH
_DB_LOCK = threading.RLock()


def _resolve_db_path() -> Path:
    """Resolve active SQLite buffer path, preserving test monkeypatches to DB_PATH."""
    if DB_PATH != _DEFAULT_DB_PATH:
        return Path(DB_PATH)
    env_path = os.getenv("OFFLINE_BUFFER_DB")
    return Path(env_path) if env_path else Path(DB_PATH)


_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS offline_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    payload     TEXT    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    retried     INTEGER NOT NULL DEFAULT 0
);
"""


def _get_conn() -> sqlite3.Connection:
    db_path = _resolve_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(_CREATE_TABLE)
    conn.commit()
    return conn


def save_event(event: ViolationEvent) -> None:
    """Persist a violation event to the local SQLite buffer."""
    payload_json = event.model_dump_json(by_alias=True)
    with _DB_LOCK:
        with contextlib.closing(_get_conn()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO offline_events (payload) VALUES (?)", (payload_json,)
                )
    logger.warning("Offline buffer: saved event for camera %s", event.cameraCode)


def increment_retries(ids: list[int]) -> None:
    """Increment the retry counter for failed events to prevent poison-pill head-of-line blocking."""
    if not ids:
        return
    placeholders = ",".join("?" * len(ids))
    with _DB_LOCK:
        with contextlib.closing(_get_conn()) as conn:
            with conn:
                conn.execute(
                    f"UPDATE offline_events SET retried = retried + 1 WHERE id IN ({placeholders})",
                    ids,
                )
    logger.warning("Offline buffer: incremented retries for %d events", len(ids))


def load_batch(max_retries: int = 3) -> tuple[list[int], list[ViolationEvent]]:
    """
    Load up to OFFLINE_BUFFER_BATCH_SIZE pending events with retried < max_retries.
    Returns (ids, events) — caller must call delete_events(ids) after successful publish.
    """
    with _DB_LOCK:
        with contextlib.closing(_get_conn()) as conn:
            rows = conn.execute(
                "SELECT id, payload FROM offline_events WHERE retried < ? ORDER BY id LIMIT ?",
                (max_retries, OFFLINE_BUFFER_BATCH_SIZE),
            ).fetchall()
    ids = [r[0] for r in rows]
    events = [ViolationEvent.model_validate_json(r[1]) for r in rows]
    return ids, events


def delete_events(ids: list[int]) -> None:
    """Remove successfully published events from the buffer."""
    if not ids:
        return
    placeholders = ",".join("?" * len(ids))
    with _DB_LOCK:
        with contextlib.closing(_get_conn()) as conn:
            with conn:
                conn.execute(f"DELETE FROM offline_events WHERE id IN ({placeholders})", ids)
    logger.info("Offline buffer: deleted %d flushed events", len(ids))


def pending_count(max_retries: int = 3) -> int:
    with _DB_LOCK:
        with contextlib.closing(_get_conn()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM offline_events WHERE retried < ?",
                (max_retries,),
            ).fetchone()
            return int(row[0]) if row else 0
