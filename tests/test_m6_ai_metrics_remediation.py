"""Regression tests for Mục 6 fixes in smart-ppe-ai-service."""

from __future__ import annotations

import base64
import importlib
import json
from pathlib import Path
import time
from unittest.mock import MagicMock, patch

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
import numpy as np
from starlette.testclient import TestClient

from app import auth as auth_mod
from app import config
from app import live_engine as le
from app.live_api import can_access_uploaded_file, is_valid_video_magic, scan_models_from_disk
from app.live_engine import LiveEngineManager, LiveStreamSession
from app.live_sync import CameraSyncManager

prod_server = importlib.import_module("app.server")
test_ui_server = importlib.import_module("test-ui.server")

_PRIV = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PUB_PEM = _PRIV.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode("utf-8")


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _mint_jwt(role: str, permissions: list[str], site_id: str | None = None, sub: str = "user-1") -> str:
    hdr = {"alg": "RS256", "typ": "JWT", "kid": "m6-key"}
    pay = {
        "sub": sub,
        "id": sub,
        "email": f"{sub}@ppe.test",
        "role": role,
        "permissions": permissions,
        "siteId": site_id,
        "siteIds": [site_id] if site_id else [],
        "exp": int(time.time()) + 3600,
        "mustChangePassword": False,
        "purpose": "ACCESS",
    }
    hb = _b64u(json.dumps(hdr, separators=(",", ":")).encode())
    pb = _b64u(json.dumps(pay, separators=(",", ":")).encode())
    sig = _PRIV.sign(f"{hb}.{pb}".encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
    return f"{hb}.{pb}.{_b64u(sig)}"


def test_hot_reload_preserves_media_trust_and_generation_guard(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    v1 = models_dir / "v1.pt"
    v2 = models_dir / "v2.pt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")

    mgr = LiveEngineManager(max_sessions=4)
    sync_mgr = CameraSyncManager(
        manager=mgr,
        dispatch_enabled=False,
        models_dir=models_dir,
        enable_reporting_sync=False,
    )

    class _FakeSess:
        camera_id = "CAM-MEDIA-1"
        camera_uuid = "0199a001-0000-7000-8000-000000000111"
        source = "http://ppe-minio:9000/ppe-evidences/private.mp4?sig=abc"
        logical_source = "media://0199a001-0000-7000-8000-000000000999"
        trusted_internal_media = True
        site_id = "0199c001-0000-7000-8000-000000000001"
        owner_user_id = "owner-user-1"
        owner_site_id = "0199c001-0000-7000-8000-000000000001"
        model_path = str(v1)
        model_version_id = "0199b001-0000-7000-8000-000000000001"
        target_fps = 25.0
        ai_fps = 10.0
        roi_polygons = None
        confirmation_duration_s = 2.0
        confirmation_duration_vest_s = 2.0
        cooldown_s = 30.0
        confidence_threshold = 0.5
        enable_no_helmet = True
        enable_no_vest = True
        enable_restricted_area = True
        enable_scene_cut = False
        dispatch_enabled = True
        auto_reconnect = True
        loop_on_eof = True
        managed = True
        status = "running"

    captured_kwargs = []

    def _spy_start(**kwargs):
        captured_kwargs.append(kwargs)
        return _FakeSess()

    mgr.start_session = _spy_start  # type: ignore[method-assign]
    sync_mgr._deploy_generation = 5

    # Stale generation aborts immediately without calling start_session
    reloaded_stale = sync_mgr._perform_session_reloads(
        [_FakeSess()], str(v2), "0199b001-0000-7000-8000-000000000002", expected_generation=4
    )
    assert reloaded_stale == 0
    assert len(captured_kwargs) == 0

    # Matching generation preserves trusted_internal_media and ownership metadata
    reloaded_ok = sync_mgr._perform_session_reloads(
        [_FakeSess()], str(v2), "0199b001-0000-7000-8000-000000000002", expected_generation=5
    )
    assert reloaded_ok == 1
    assert captured_kwargs[0]["trusted_internal_media"] is True
    assert captured_kwargs[0]["logical_source"] == "media://0199a001-0000-7000-8000-000000000999"
    assert captured_kwargs[0]["owner_user_id"] == "owner-user-1"
    assert captured_kwargs[0]["owner_site_id"] == "0199c001-0000-7000-8000-000000000001"


def test_magic_bytes_onnx_listing_and_non_admin_isolation(tmp_path: Path, monkeypatch):
    # Reject 4-byte length prefix without valid brand at offset 4
    assert is_valid_video_magic(b"\x00\x00\x00\x14EXECPAYLOAD!") is False
    assert is_valid_video_magic(b"\x00\x00\x00\x20PAYLOAD12345") is False
    assert test_ui_server._is_valid_video_magic(b"\x00\x00\x00\x14NOTVALID1234") is False
    assert is_valid_video_magic(b"\x00\x00\x00\x14qt  isom\x00\x00") is True
    assert is_valid_video_magic(b"\x00\x00\x00\x18ftypmp42\x00\x00") is True

    # Scan includes both .pt and .onnx weights
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "a.pt").write_bytes(b"x" * 2048)
    (models_dir / "b.onnx").write_bytes(b"y" * 2048)
    listed = scan_models_from_disk(models_dir)
    assert {item["path"] for item in listed} == {"models/a.pt", "models/b.onnx"}

    # Non-admin with PPE_MODEL_MANAGE cannot access legacy/cross-site uploads
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / ".uploads_meta.json").write_text(
        json.dumps({"site_a.mp4": {"user_id": "u-a", "site_id": "site-a"}}),
        encoding="utf-8",
    )
    mgr_b = auth_mod.AuthContext(
        user_id="u-b",
        role="SAFETY_MANAGER",
        permissions={"PPE_MODEL_MANAGE", "PPE_CAMERA_MANAGE"},
        site_ids={"site-b"},
        is_admin=False,
    )
    assert can_access_uploaded_file("site_a.mp4", upload_dir, mgr_b) is False

    # Redact model_path for non-admin on /api/live/sessions and /api/live/{id}/stats, expose offline_jobs_supported
    monkeypatch.setattr(config, "JWT_PUBLIC_KEY", _PUB_PEM)
    monkeypatch.setattr(config, "GATEWAY_INTERNAL_SECRET", "")
    auth_mod.clear_auth_caches()

    site_id = "0199c001-0000-7000-8000-0000000000aa"
    sess = LiveStreamSession(
        camera_id="CAM-REDACT",
        site_id=site_id,
        source="0",
        model_path="/app/models/yolo11s_joint_phase3.pt",
        dispatch_enabled=False,
    )
    with le.live_engine_manager._lock:
        le.live_engine_manager._sessions["CAM-REDACT"] = sess

    try:
        client = TestClient(prod_server.app, base_url="http://localhost")
        mgr_tok = _mint_jwt("SAFETY_MANAGER", ["PPE_CAMERA_READ", "PPE_MODEL_READ"], site_id=site_id)
        adm_tok = _mint_jwt("ADMIN", ["PPE_CAMERA_READ", "PPE_MODEL_READ"], sub="admin-redact")

        res_cfg = client.get("/api/live/config", headers={"Authorization": f"Bearer {adm_tok}"})
        assert res_cfg.status_code == 200
        assert res_cfg.json()["offline_jobs_supported"] is False

        res_sess_mgr = client.get("/api/live/sessions", headers={"Authorization": f"Bearer {mgr_tok}"})
        assert res_sess_mgr.status_code == 200
        assert res_sess_mgr.json()[0]["model_path"] == "yolo11s_joint_phase3.pt"

        res_stats_mgr = client.get("/api/live/CAM-REDACT/stats", headers={"Authorization": f"Bearer {mgr_tok}"})
        assert res_stats_mgr.status_code == 200
        assert res_stats_mgr.json()["model_path"] == "yolo11s_joint_phase3.pt"
        assert res_stats_mgr.json()["active_config"]["model_path"] == "yolo11s_joint_phase3.pt"

        res_sess_adm = client.get("/api/live/sessions", headers={"Authorization": f"Bearer {adm_tok}"})
        assert res_sess_adm.status_code == 200
        assert res_sess_adm.json()[0]["model_path"].endswith("yolo11s_joint_phase3.pt")
    finally:
        with le.live_engine_manager._lock:
            le.live_engine_manager._sessions.pop("CAM-REDACT", None)

    # Test-UI sandbox exposes /api/health and /studio/api/live/config with offline_jobs_supported=True
    with TestClient(test_ui_server.app, base_url="http://127.0.0.1") as sb_client:
        assert sb_client.get("/api/health").status_code == 200
        sb_cfg = sb_client.get("/studio/api/live/config")
        assert sb_cfg.status_code == 200
        assert sb_cfg.json()["offline_jobs_supported"] is True


def test_telemetry_includes_stat_date_e2e_count_and_flushes_on_stop(tmp_path: Path):
    cam_uuid = "0199a001-0000-7000-8000-000000000555"
    sess = LiveStreamSession(
        camera_id="CAM-FLUSH",
        camera_uuid=cam_uuid,
        source="0",
        dispatch_enabled=False,
    )
    sess._telemetry_frames_delta = 12
    sess._infer_latencies_ms = [20.0, 30.0]
    sess._e2e_latencies_ms = [180.0, 220.0, 260.0]

    drained = sess.drain_telemetry_batch()
    assert drained is not None
    payload, _rollback = drained
    assert payload["e2eAlertCount"] == 3
    assert payload["e2eAlertLatencyMs"] == 220.0
    assert len(payload["statDate"]) == 10

    # Hook flushes accumulated telemetry before session stop
    mgr = LiveEngineManager(max_sessions=2)
    flushed_calls = []
    mgr.set_telemetry_flush_callback(lambda s: flushed_calls.append(s.camera_id))
    dummy = MagicMock(camera_id="CAM-STOP")
    with mgr._lock:
        mgr._sessions["CAM-STOP"] = dummy
    assert mgr.stop_session("CAM-STOP") is True
    assert flushed_calls == ["CAM-STOP"]
    assert dummy.stop.called
