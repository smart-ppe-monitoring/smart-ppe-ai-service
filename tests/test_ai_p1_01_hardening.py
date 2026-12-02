"""Regression tests for AI-P1-01 hardening in smart-ppe-ai-service."""

from __future__ import annotations

import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path
import socket
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from starlette.testclient import TestClient

from app import config
from app.auth import AuthContext
import app.events.kafka_publisher as kafka_publisher_mod
import app.events.offline_buffer as offline_buffer_mod
from app.live_api import resolve_live_source
from app.live_engine import LiveStreamSession, live_engine_manager
from app import main as main_mod
from app.schemas.violation_event import (
    BoundingBox,
    Detection as SchemaDetection,
    Evidence,
    FrameResolution,
    ViolationEvent,
    ViolationItem,
)
from app import server as prod_server

test_ui_server = importlib.import_module("test-ui.server")


def _make_sample_event(cam: str = "CAM-TEST") -> ViolationEvent:
    return ViolationEvent(
        cameraCode=cam,
        timestamp="2026-12-03T00:00:00.000Z",
        evidence=Evidence(
            snapshotUrl="http://localhost:9000/ppe-evidences/snap.jpg",
            frameResolution=FrameResolution(width=1280, height=720),
        ),
        detections=[
            SchemaDetection.model_validate(
                {
                    "class": "PERSON",
                    "confidence": 0.95,
                    "box": BoundingBox(x=10.0, y=20.0, width=80.0, height=200.0),
                    "trackId": 1,
                }
            )
        ],
        violations=[
            ViolationItem(
                violationType="NO_HELMET",
                severity="HIGH",
                confidence=0.95,
            )
        ],
    )


def test_offline_buffer_env_path_dir_creation_wal_and_thread_safety(tmp_path, monkeypatch):
    nested_db = tmp_path / "nested" / "data" / "offline_buffer.db"
    monkeypatch.setenv("OFFLINE_BUFFER_DB", str(nested_db))
    monkeypatch.setattr(offline_buffer_mod, "DB_PATH", offline_buffer_mod._DEFAULT_DB_PATH)

    def _worker(idx: int) -> None:
        offline_buffer_mod.save_event(_make_sample_event(f"CAM-{idx}"))

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_worker, range(12)))

    assert nested_db.exists()
    assert offline_buffer_mod.pending_count() == 12

    with contextlib.closing(offline_buffer_mod._get_conn()) as conn:
        mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
    assert mode_row is not None
    assert str(mode_row[0]).lower() == "wal"


def test_ssrf_blocks_private_ips_and_fails_closed_on_dns_error(tmp_path, monkeypatch):
    for private_url in (
        "rtsp://10.0.0.5:554/stream",
        "rtsp://172.16.0.10:554/stream",
        "rtsp://192.168.1.10:554/stream",
        "rtsp://100.64.0.1:554/stream",
        "rtsp://[fd12:3456::1]:554/stream",
        "rtsp://[::ffff:192.168.1.1]:554/stream",
    ):
        with pytest.raises(Exception) as exc:
            resolve_live_source(private_url, upload_dir=tmp_path)
        assert getattr(exc.value, "status_code", 400) == 400

    # Explicit RTSP allowlist permits approved private camera LAN IPs
    assert (
        resolve_live_source(
            "rtsp://10.0.0.5:554/stream",
            upload_dir=tmp_path,
            allowed_rtsp_hosts={"10.0.0.5"},
        )
        == "rtsp://10.0.0.5:554/stream"
    )

    # Loopback & cloud metadata must STILL stay blocked even if accidentally allowlisted
    for dangerous_url, dangerous_host in (
        ("rtsp://127.0.0.1:554/s", "127.0.0.1"),
        ("rtsp://169.254.169.254/latest/meta-data", "169.254.169.254"),
    ):
        with pytest.raises(Exception) as exc:
            resolve_live_source(
                dangerous_url,
                upload_dir=tmp_path,
                allowed_rtsp_hosts={dangerous_host},
            )
        assert getattr(exc.value, "status_code", 400) == 400

    # DNS failure must fail closed
    def _fail_dns(*_args, **_kwargs):
        raise socket.gaierror("DNS resolution failed")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_dns)
    with pytest.raises(Exception) as exc:
        resolve_live_source("rtsp://camera.example.com:554/live", upload_dir=tmp_path)
    assert getattr(exc.value, "status_code", 400) == 400

    # Domain resolving to RFC1918 private IP must be blocked unless allowlisted
    def _private_dns(*_args, **_kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.10.20", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", _private_dns)
    with pytest.raises(Exception) as exc:
        resolve_live_source("rtsp://camera.example.com:554/live", upload_dir=tmp_path)
    assert getattr(exc.value, "status_code", 400) == 400

    assert (
        resolve_live_source(
            "rtsp://camera.example.com:554/live",
            upload_dir=tmp_path,
            allowed_rtsp_hosts={"camera.example.com"},
        )
        == "rtsp://camera.example.com:554/live"
    )


def test_live_cctv_uses_monotonic_clock_ignoring_90000_rtp_fps(monkeypatch):
    clock = {"perf": 0.0, "mono": 100.0}

    class _FakeReader:
        fps = 90000.0
        original_source = "rtsp://93.184.216.34:554/live"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            clock["perf"] = 0.0
            clock["mono"] = 100.0
            yield (1, np.zeros((64, 64, 3), dtype=np.uint8))
            clock["perf"] = 0.25
            clock["mono"] = 100.25
            yield (2, np.zeros((64, 64, 3), dtype=np.uint8))

        def release(self):
            pass

    monkeypatch.setattr(time, "perf_counter", lambda: clock["perf"])
    monkeypatch.setattr(time, "monotonic", lambda: clock["mono"])

    observed_t: list[float] = []
    session = LiveStreamSession(
        camera_id="CAM-RTSP-90K",
        source="rtsp://93.184.216.34:554/live",
        dispatch_enabled=False,
        auto_reconnect=False,
        enable_scene_cut=False,
        target_fps=25.0,
        ai_fps=10.0,
    )

    def _capture_ai_step(_fn, _fr, t_frame_s, *_args):
        observed_t.append(t_frame_s)

    monkeypatch.setattr(session, "_process_ai_step", _capture_ai_step)

    with patch("app.live_engine.VideoReader", return_value=_FakeReader()), patch(
        "app.live_engine.Detector", return_value=MagicMock()
    ):
        session._run_loop()

    assert len(observed_t) == 2
    assert observed_t[0] == 0.0
    # Must reflect ~0.25s monotonic elapsed, NOT 1/90000 (~0.00001s)
    assert observed_t[1] >= 0.2


def test_start_production_live_offloads_start_session_to_thread(monkeypatch):
    req = prod_server.ProductionLiveStartRequest(
        camera_id="CAM-ASYNC",
        source="0",
    )
    auth = AuthContext(user_id="018f0000-0000-7000-8000-000000000001", is_admin=True)
    fake_session = MagicMock(
        camera_id="CAM-ASYNC",
        camera_uuid=None,
        site_id=config.SITE_CODE,
        target_fps=25.0,
        ai_fps=15.0,
        dispatch_enabled=False,
    )

    to_thread_calls: list[object] = []
    orig_to_thread = asyncio.to_thread

    async def _spy_to_thread(func, *args, **kwargs):
        to_thread_calls.append(func)
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)
    monkeypatch.setattr(live_engine_manager, "start_session", lambda **_kw: fake_session)

    res = asyncio.run(prod_server.start_production_live(req, auth))
    assert res["status"] == "started"
    assert live_engine_manager.start_session in to_thread_calls


def test_kafka_publisher_lock_poller_and_clean_flush(monkeypatch):
    poll_event = threading.Event()
    created_instances = 0

    class _FakeProducer:
        def __init__(self, _conf):
            nonlocal created_instances
            created_instances += 1
            self.poll_calls = 0
            self.flushed = False

        def poll(self, _timeout=0):
            self.poll_calls += 1
            poll_event.set()
            return 0

        def produce(self, **_kwargs):
            pass

        def flush(self, _timeout=5.0):
            self.flushed = True
            return 0

    kafka_publisher_mod.flush_producer(timeout=0.1)
    monkeypatch.setattr(kafka_publisher_mod, "_producer", None)
    monkeypatch.setattr(kafka_publisher_mod, "Producer", _FakeProducer)

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            producers = list(pool.map(lambda _: kafka_publisher_mod.get_producer(), range(4)))
        assert created_instances == 1
        assert len({id(p) for p in producers}) == 1
        assert poll_event.wait(timeout=1.5), "Background poller must invoke Producer.poll()"
    finally:
        remaining = kafka_publisher_mod.flush_producer(timeout=0.5)
        fake_prod = kafka_publisher_mod._producer
        monkeypatch.setattr(kafka_publisher_mod, "_producer", None)

    assert remaining == 0
    assert fake_prod is not None and fake_prod.flushed is True


def test_main_run_pipeline_uses_default_source_not_missing_video_source(monkeypatch):
    monkeypatch.setattr(config, "DEFAULT_SOURCE", "")
    # Before fix, this raised AttributeError: module 'app.config' has no attribute 'VIDEO_SOURCE'
    with patch("app.main.VideoReader", side_effect=main_mod.VideoSourceError("no source")):
        rc = main_mod.run_pipeline(source=None)
    assert rc == 1


def test_test_ui_studio_api_prefix_compatibility():
    with TestClient(test_ui_server.app, base_url="http://127.0.0.1") as client:
        r_direct = client.get("/api/models")
        r_studio = client.get("/studio/api/models")
    assert r_direct.status_code == 200
    assert r_studio.status_code == 200
    assert r_studio.json() == r_direct.json()
