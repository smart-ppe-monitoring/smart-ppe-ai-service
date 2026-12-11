"""Regression tests for Mục 3 (Camera & Live AI) backend hardening in smart-ppe-ai-service."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import threading
import time
from unittest.mock import patch

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
import numpy as np
from starlette.testclient import TestClient

from app import auth as auth_mod
from app import config
from app import live_engine as le
from app.clients.backend_client import (
    parse_camera_media_file_id,
    resolve_media_video_presigned_url_sync,
)
from app.live_engine import LiveEngineManager, LiveStreamSession
from app.live_sync import _extract_roi_polygons_from_config
from app.video.stream_security import (
    _is_blocked_stream_host,
    validate_stream_url_safety,
)

prod_server = importlib.import_module("app.server")
prod_app = prod_server.app

_PRIV_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PUB_PEM = _PRIV_KEY.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode("utf-8")

SITE_A = "0199a001-0000-7000-8000-0000000000aa"
SITE_B = "0199a001-0000-7000-8000-0000000000bb"
FILE_UUID = "0199a001-0000-7000-8000-000000000f01"


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _mint_jwt(
    *,
    sub: str = "0199a001-0000-7000-8000-000000000099",
    role: str = "SAFETY_MANAGER",
    permissions: list[str] | None = None,
    site_id: str | None = SITE_A,
    site_ids: list[str] | None = None,
    exp_offset: int = 3600,
) -> str:
    header = {"alg": "RS256", "typ": "JWT", "kid": "m3-k1"}
    payload: dict = {
        "sub": sub,
        "id": sub,
        "role": role,
        "purpose": "ACCESS",
        "exp": int(time.time()) + exp_offset,
    }
    if permissions is not None:
        payload["permissions"] = permissions
    if site_id is not None:
        payload["siteId"] = site_id
    if site_ids is not None:
        payload["siteIds"] = site_ids

    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _PRIV_KEY.sign(
        f"{h_b64}.{p_b64}".encode("ascii"),
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    return f"{h_b64}.{p_b64}.{_b64u(sig)}"


def test_m3_media_uri_parse_and_m2m_presign_resolution(monkeypatch):
    assert parse_camera_media_file_id(f"media://{FILE_UUID}") == FILE_UUID
    assert parse_camera_media_file_id(f"media://camera-videos/{FILE_UUID}") == FILE_UUID
    assert parse_camera_media_file_id("rtsp://10.0.0.5:554/stream1") is None

    monkeypatch.setattr(config, "MEDIA_SERVICE_URL", "http://media-service:8890")
    monkeypatch.setattr(config, "INTERNAL_SERVICE_TOKEN", "m3-internal-secret-token")

    captured: dict = {}

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "success": True,
                "data": {
                    "fileId": FILE_UUID,
                    "siteId": SITE_A,
                    "presignedUrl": "http://ppe-minio:9000/ppe-evidences/camera-videos/demo.mp4?X-Amz-Signature=abc",
                    "expiresIn": 900,
                },
            }

    class _FakeClient:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None, headers=None):
            captured["url"] = url
            captured["params"] = params
            captured["headers"] = headers
            return _FakeResp()

    with patch("app.clients.backend_client.httpx.Client", _FakeClient):
        url = resolve_media_video_presigned_url_sync(FILE_UUID, site_id=SITE_A)

    assert url is not None and "X-Amz-Signature=abc" in url
    assert captured["url"] == f"http://media-service:8890/api/v1/files/internal/camera-videos/{FILE_UUID}/presign"
    assert captured["params"] == {"siteId": SITE_A}
    assert captured["headers"]["x-internal-service-token"] == "m3-internal-secret-token"


def test_m3_stream_security_blocks_docker_bridge_unless_cidr_or_trusted_media():
    assert _is_blocked_stream_host("172.18.0.5") is True
    assert _is_blocked_stream_host("fd00:1234::1") is True
    assert _is_blocked_stream_host("169.254.169.254") is True

    # CIDR allowlist permits configured private camera subnet
    assert _is_blocked_stream_host("172.18.0.5", allowed_rtsp_cidrs=["172.18.0.0/16"]) is False
    validate_stream_url_safety(
        "rtsp://admin:pw@192.168.10.20:554/stream1",
        allowed_rtsp_cidrs=["192.168.10.0/24"],
    )

    # trusted_internal_media permits internal MinIO hostname while blocking metadata/localhost
    assert _is_blocked_stream_host("ppe-minio", trusted_internal_media=True) is False
    assert _is_blocked_stream_host("metadata.google.internal", trusted_internal_media=True) is True
    assert _is_blocked_stream_host("localhost", trusted_internal_media=True) is True


def test_m3_extract_roi_polygons_prefers_multi_polygon_without_duplicate():
    poly0 = [{"x": 0.1, "y": 0.1}, {"x": 0.4, "y": 0.1}, {"x": 0.4, "y": 0.4}]
    poly1 = [{"x": 0.5, "y": 0.5}, {"x": 0.9, "y": 0.5}, {"x": 0.9, "y": 0.9}]
    area_poly = [{"x": 0.2, "y": 0.6}, {"x": 0.4, "y": 0.6}, {"x": 0.4, "y": 0.9}]

    extracted = _extract_roi_polygons_from_config(
        {
            "roiPolygon": poly0,
            "roiPolygons": [{"name": "Zone A", "points": poly0}, {"name": "Zone B", "points": poly1}],
            "restrictedAreas": [
                {"enabled": True, "polygon": area_poly},
                {"enabled": True, "polygon": poly0},  # duplicate with Zone A should be skipped
                {"enabled": False, "polygon": poly1},
            ],
        }
    )
    assert extracted is not None
    assert len(extracted) == 3


def test_m3_anti_zombie_stop_skip_encode_and_async_mjpeg_disconnect(monkeypatch):
    sess = LiveStreamSession(camera_id="CAM-ZOMBIE", source="0")
    sess.stop()
    # Anti-zombie: start() after stop() must not spawn a background thread
    sess.start()
    assert sess._thread is None
    assert sess._closed.is_set()

    # Encode skip when active_viewers == 0
    raw_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    fps_win: list[float] = []
    with patch("app.live_engine.draw_detections") as mock_draw:
        sess._encode_and_publish_frame(raw_frame, fps_win)
        assert mock_draw.call_count == 0
        assert sess.metrics["fps"] >= 1.0

    # When a viewer is active (and not stopped), draw_detections + imencode executes
    sess2 = LiveStreamSession(camera_id="CAM-VIEW", source="0")
    sess2.status = "running"
    assert sess2.acquire_viewer(max_viewers=1) is True
    assert sess2.acquire_viewer(max_viewers=1) is False  # viewer cap enforced
    with patch("app.live_engine.draw_detections") as mock_draw:
        sess2._encode_and_publish_frame(raw_frame, fps_win)
        assert mock_draw.call_count == 1
        assert sess2._jpeg_seq > 1

    # Expired token causes generate_mjpeg_async to terminate and release viewer slot
    class _FakeReq:
        async def is_disconnected(self):
            return False

    async def _drain():
        chunks = []
        async for chunk in sess2.generate_mjpeg_async(
            request=_FakeReq(),
            token_exp=time.time() - 5.0,
            slot_acquired=True,
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(_drain())
    assert chunks == []
    assert sess2.active_viewers == 0
    sess2.stop()


def test_m3_manager_prunes_stale_sessions_and_stops_old_outside_lock(monkeypatch):
    monkeypatch.setattr(config, "LIVE_STALE_SESSION_TTL_S", 10.0)
    mgr = LiveEngineManager(max_sessions=4)

    lock_was_held_during_stop = {"value": False}

    class _FakeSess(LiveStreamSession):
        def start(self):
            self.status = "running"

        def stop(self):
            lock_was_held_during_stop["value"] = mgr._lock.locked()
            self._stop_requested.set()
            self._closed.set()
            self.status = "stopped"
            self._ended_at = time.time() - 60.0

    with patch("app.live_engine.LiveStreamSession", _FakeSess):
        mgr.start_session(camera_id="CAM-1", source="rtsp://192.0.2.1/s1")
        mgr.start_session(camera_id="CAM-1", source="rtsp://192.0.2.2/s2")
        assert lock_was_held_during_stop["value"] is False

        stale = LiveStreamSession(camera_id="CAM-STALE", source="0")
        stale.status = "stopped"
        stale._ended_at = time.time() - 120.0
        with mgr._lock:
            mgr._sessions["CAM-STALE"] = stale
        assert mgr.prune_stale_sessions(ttl_s=10.0) == 1
        assert mgr.get_session("CAM-STALE") is None
        mgr.stop_all()


def test_m3_prod_server_gateway_secret_upload_isolation_and_config_sanitization(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "JWT_PUBLIC_KEY", _PUB_PEM)
    monkeypatch.setattr(prod_server, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(config, "GATEWAY_INTERNAL_SECRET", "prod-gw-secret-32chars-minimum!!")
    auth_mod.clear_auth_caches()

    client = TestClient(prod_app, base_url="http://localhost")

    # 1. X-Gateway-Secret blocks direct access while allowing /health
    assert client.get("/health").status_code == 200
    assert client.get("/api/live/config").status_code == 403

    gw_hdr = {"x-gateway-secret": "prod-gw-secret-32chars-minimum!!"}
    mgr_a_tok = _mint_jwt(sub="mgr-a", role="SAFETY_MANAGER", site_id=SITE_A)
    mgr_b_tok = _mint_jwt(sub="mgr-b", role="SAFETY_MANAGER", site_id=SITE_B)
    admin_tok = _mint_jwt(sub="admin-1", role="ADMIN", site_id=None)

    # 2. Non-ADMIN /api/live/config omits internal paths/cross-site skipped codes
    res_mgr_cfg = client.get(
        "/api/live/config",
        headers={**gw_hdr, "Authorization": f"Bearer {mgr_a_tok}"},
    )
    assert res_mgr_cfg.status_code == 200
    assert "active_model_path" not in res_mgr_cfg.json()["sync"]
    assert "skipped_over_limit" not in res_mgr_cfg.json()["sync"]

    res_adm_cfg = client.get(
        "/api/live/config",
        headers={**gw_hdr, "Authorization": f"Bearer {admin_tok}"},
    )
    assert res_adm_cfg.status_code == 200
    assert "skipped_over_limit" in res_adm_cfg.json()["sync"]

    # 3. Upload site isolation & fail-closed unassigned user on /api/live/start
    valid_mp4 = b"\x00\x00\x00\x18ftypisom" + (b"\x00" * 16384)
    up_res = client.post(
        "/api/upload",
        headers={**gw_hdr, "Authorization": f"Bearer {mgr_a_tok}"},
        files={"file": ("site_a.mp4", valid_mp4, "video/mp4")},
    )
    assert up_res.status_code == 200
    up_file = up_res.json()["filename"]

    unassigned_mgr = _mint_jwt(sub="mgr-empty", role="SAFETY_MANAGER", site_id=None, site_ids=[])
    res_empty_site_start = client.post(
        "/api/live/start",
        headers={**gw_hdr, "Authorization": f"Bearer {unassigned_mgr}"},
        json={"camera_id": "CAM-NO-SITE", "source": "0"},
    )
    assert res_empty_site_start.status_code == 403

    # Manager B cannot start Manager A's uploaded file even if they guess its filename
    res_cross_site = client.post(
        "/api/live/start",
        headers={**gw_hdr, "Authorization": f"Bearer {mgr_b_tok}"},
        json={"camera_id": "CAM-CROSS", "source": up_file},
    )
    assert res_cross_site.status_code == 403

    # 4. Private media://<fileId> start enforces cross-site check and uses trusted_internal_media
    with patch("app.server.resolve_media_video_presign_info_sync") as mock_presign, \
         patch("app.live_engine.VideoReader"), \
         patch("app.live_engine.Detector"):
        mock_presign.return_value = {
            "fileId": FILE_UUID,
            "siteId": SITE_A,
            "presignedUrl": "http://ppe-minio:9000/ppe-evidences/camera-videos/test.mp4?X-Amz-Signature=xyz",
            "expiresIn": 900,
        }
        res_cross_media = client.post(
            "/api/live/start",
            headers={**gw_hdr, "Authorization": f"Bearer {mgr_b_tok}"},
            json={"camera_id": "CAM-MEDIA-B", "source": f"media://{FILE_UUID}"},
        )
        assert res_cross_media.status_code == 403

        res_ok_media = client.post(
            "/api/live/start",
            headers={**gw_hdr, "Authorization": f"Bearer {mgr_a_tok}"},
            json={"camera_id": "CAM-MEDIA-A", "source": f"media://{FILE_UUID}"},
        )
        assert res_ok_media.status_code == 200
        sess = le.live_engine_manager.get_session("CAM-MEDIA-A")
        assert sess is not None
        assert sess.trusted_internal_media is True
        assert sess.logical_source == f"media://{FILE_UUID}"
        le.live_engine_manager.stop_all()
