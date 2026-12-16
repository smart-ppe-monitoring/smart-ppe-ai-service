from __future__ import annotations

import base64
import json
import socket
import threading
import time
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from app import auth as auth_mod
from app import config
from app.constants import SEVERITY_CRITICAL, VIOLATION_RESTRICTED_AREA
import app.events as events_mod
from app.events import offline_buffer
from app.live_api import create_common_live_router
from app.live_engine import LiveEngineManager, LiveStreamSession, live_engine_manager
from app.live_sync import CameraSyncManager
from app.main import _build_violation_event, mask_credentials
from app.rules.deduplication import ViolationEvent as DedupEvent
from app.schemas.violation_event import ViolationEvent
from app.video.stream_security import (
    resolve_safe_http_stream_redirects,
    validate_stream_url_safety,
)
from app.video.video_reader import mask_source


def test_restricted_area_maps_to_critical_severity():
    ev = DedupEvent(
        event_id="evt-m10-1",
        camera_id="CAM-01",
        person_track_id=7,
        canonical_person_id=7,
        violation_type=VIOLATION_RESTRICTED_AREA,
        start_t=1.0,
        confirmed_t=3.0,
        duration_s=2.0,
    )
    payload = _build_violation_event(
        ev=ev,
        frame_w=1280,
        frame_h=720,
        snapshot_url="https://cdn.example.com/snap.jpg",
        all_detections=[],
        model_name="yolo11s_joint_phase3.pt",
    )
    assert payload.violations[0].severity == SEVERITY_CRITICAL
    assert payload.summary is not None
    assert payload.summary.highestSeverity == SEVERITY_CRITICAL


def test_mask_credentials_and_source_non_greedy_at():
    raw = "rtsp://admin:p@ss:123@192.168.1.50:554/stream?email=user@domain.com"
    masked_main = mask_credentials(raw)
    masked_vid = mask_source(raw)
    assert "p@ss:123" not in masked_main
    assert "p@ss:123" not in masked_vid
    assert masked_main.startswith("rtsp://admin:***@")
    assert masked_vid.startswith("rtsp://admin:***@")


def test_http_stream_and_redirects_do_not_inherit_rtsp_cidr_or_host_allowlist():
    with pytest.raises(ValueError):
        validate_stream_url_safety(
            "http://192.168.1.25/live.m3u8",
            allowed_rtsp_hosts={"192.168.1.25"},
            allowed_rtsp_cidrs=["192.168.1.0/24"],
        )

    with pytest.raises(ValueError):
        resolve_safe_http_stream_redirects(
            "http://192.168.1.25/live.m3u8",
            allowed_rtsp_hosts={"192.168.1.25"},
            allowed_rtsp_cidrs=["192.168.1.0/24"],
        )

    # RTSP still honours RTSP allowlist
    validate_stream_url_safety(
        "rtsp://192.168.1.25:554/ch1",
        allowed_rtsp_hosts={"192.168.1.25"},
        allowed_rtsp_cidrs=["192.168.1.0/24"],
    )


def test_offline_buffer_dead_letters_corrupt_row_without_poisoning_valid(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "offline_test.db"
    monkeypatch.setattr(offline_buffer, "DB_PATH", db_file)

    ev = ViolationEvent.model_validate(
        {
            "cameraCode": "CAM-01",
            "timestamp": "2026-12-16T08:00:00.000Z",
            "evidence": {"snapshotUrl": "http://localhost:9000/ppe-evidences/a.jpg"},
            "detections": [],
            "violations": [
                {
                    "violationType": "NO_HELMET",
                    "severity": "HIGH",
                    "description": "Missing helmet",
                    "confidence": 0.9,
                }
            ],
        }
    )
    offline_buffer.save_event(ev)
    with offline_buffer._get_conn() as conn:
        with conn:
            conn.execute("INSERT INTO offline_events (payload) VALUES (?)", ("{not-valid-json",))

    ids, events = offline_buffer.load_batch()
    assert len(ids) == 1
    assert len(events) == 1
    assert events[0].cameraCode == "CAM-01"
    # Second call should return only the valid row; corrupt row is dead-lettered (retried=3)
    with offline_buffer._get_conn() as conn:
        corrupt_row = conn.execute(
            "SELECT retried FROM offline_events WHERE payload = ?",
            ("{not-valid-json",),
        ).fetchone()
    assert corrupt_row is not None and corrupt_row[0] >= 3


def test_flush_offline_buffer_keeps_rows_when_kafka_flush_incomplete(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "offline_flush.db"
    monkeypatch.setattr(offline_buffer, "DB_PATH", db_file)
    ev = ViolationEvent.model_validate(
        {
            "cameraCode": "CAM-02",
            "timestamp": "2026-12-16T08:00:00.000Z",
            "evidence": {"snapshotUrl": "http://localhost:9000/ppe-evidences/b.jpg"},
            "detections": [],
            "violations": [
                {
                    "violationType": "NO_VEST",
                    "severity": "MEDIUM",
                    "description": "Missing vest",
                    "confidence": 0.85,
                }
            ],
        }
    )
    offline_buffer.save_event(ev)

    monkeypatch.setattr(events_mod, "publish_violation", lambda _e: None)
    monkeypatch.setattr(events_mod, "flush_producer", lambda **_kwargs: 1)
    monkeypatch.setattr(events_mod, "publish_batch_sync", lambda _evs: (_ for _ in ()).throw(ConnectionError("down")))

    flushed = events_mod.flush_offline_buffer(sync=False)
    assert flushed == 0
    assert offline_buffer.pending_count() == 1


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def test_auth_skips_forced_jwks_on_expired_token(monkeypatch):
    jwks_calls: list[bool] = []
    monkeypatch.setattr(
        auth_mod,
        "_get_candidate_rsa_keys",
        lambda kid, force_jwks=False: jwks_calls.append(force_jwks) or [],
    )
    header = _b64url(json.dumps({"alg": "RS256", "kid": "k1"}).encode())
    payload = _b64url(json.dumps({"sub": "u1", "exp": time.time() - 60, "purpose": "ACCESS"}).encode())
    sig = _b64url(b"fakesig")
    with pytest.raises(HTTPException) as exc_info:
        auth_mod.verify_jwt_token(f"{header}.{payload}.{sig}")
    assert exc_info.value.status_code == 401
    assert jwks_calls == [False]


def test_auth_redis_revocation_check_with_mock_socket(monkeypatch):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    stop_flag = threading.Event()
    revoked_ms = str(int((time.time() + 10) * 1000))

    def _serve():
        srv.settimeout(0.2)
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.recv(1024)
                val_bytes = revoked_ms.encode("ascii")
                conn.sendall(f"${len(val_bytes)}\r\n".encode("ascii") + val_bytes + b"\r\n")

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    try:
        monkeypatch.setattr(config, "REDIS_ENABLED", True)
        monkeypatch.setattr(config, "REDIS_HOST", "127.0.0.1")
        monkeypatch.setattr(config, "REDIS_PORT", port)
        monkeypatch.setattr(config, "REDIS_PASSWORD", "")
        monkeypatch.setattr(config, "REDIS_URL", "")
        assert auth_mod._is_token_revoked_in_redis("user-1", time.time()) is True
    finally:
        stop_flag.set()
        srv.close()
        t.join(timeout=1.0)


def test_live_engine_updates_refreshed_media_source_and_sync_retries_reload_error(tmp_path: Path):
    mgr = LiveEngineManager(max_sessions=4)
    sess = LiveStreamSession(
        camera_id="CAM-R1",
        source="http://media-service:8890/old-presign",
        logical_source="media://file-123",
        trusted_internal_media=True,
        auto_reconnect=False,
    )
    sess.status = "reconnecting"
    sess._thread = None
    mgr._sessions["CAM-R1"] = sess

    updated = mgr.start_session(
        camera_id="CAM-R1",
        source="http://media-service:8890/new-presign",
        logical_source="media://file-123",
        trusted_internal_media=True,
    )
    assert updated.source == "http://media-service:8890/new-presign"
    mgr.stop_all()

    weights = tmp_path / "yolo_ok.pt"
    weights.write_bytes(b"weights" * 300)
    sync_mgr = CameraSyncManager(manager=LiveEngineManager(), models_dir=tmp_path, enable_reporting_sync=True)
    sync_mgr.active_model_version_id = "01950000-0000-7000-8000-000000000099"
    sync_mgr.active_model_expected_path = "models/yolo_ok.pt"
    sync_mgr.active_model_path = str(weights.resolve())
    sync_mgr.active_model_sync_status = "reload_error"

    with patch(
        "app.live_sync.fetch_internal_active_model_version_sync",
        return_value={
            "id": "01950000-0000-7000-8000-000000000099",
            "version": "v1",
            "modelPath": "models/yolo_ok.pt",
        },
    ):
        res = sync_mgr.sync_active_model_once()
    assert res is not None and res["applied"] is True and res["status"] == "synced"


def test_live_api_stream_releases_viewer_slot_once_via_background_task(tmp_path: Path):
    from fastapi import FastAPI

    test_app = FastAPI()
    test_app.include_router(create_common_live_router(models_dir=tmp_path, upload_dir=tmp_path, enforce_auth=False))

    class _FakeSess:
        camera_id = "CAM-V1"
        camera_uuid = None
        site_id = "SITE-01"
        status = "running"
        managed = False
        dispatch_enabled = False
        model_path = None
        model_version_id = None
        reconnect_count = 0
        metrics = {}
        recent_violations = []
        active_viewers = 0

        def acquire_viewer(self, max_viewers=None):
            self.active_viewers += 1
            return True

        def release_viewer(self):
            self.active_viewers = max(0, self.active_viewers - 1)

        async def generate_mjpeg_async(self, request=None, token_exp=None, slot_acquired=False, on_release=None):
            try:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\nabc\r\n"
            finally:
                if callable(on_release):
                    on_release()
                else:
                    self.release_viewer()

    fake = _FakeSess()
    with patch.object(live_engine_manager, "get_session", return_value=fake):
        client = TestClient(test_app)
        resp = client.get("/api/live/CAM-V1/stream")
        assert resp.status_code == 200
        assert fake.active_viewers == 0
