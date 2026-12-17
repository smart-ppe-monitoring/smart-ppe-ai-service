"""Regression tests for smart-ppe-ai-service Issue #3 (Re-verify Part 6)."""

from __future__ import annotations

import base64
import importlib
import json
import logging
import os
from pathlib import Path
import socket
import threading
import time
from unittest.mock import MagicMock, patch

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
import httpx
import pytest
from starlette.testclient import TestClient

from app import auth as auth_mod
from app import config
from app import events as events_mod
from app import live_engine as le
import app.events.offline_buffer as offline_buffer_mod
from app.clients.backend_client import fetch_system_default_rules
from app.constants import EVENT_AI_MODEL_DEPLOYED
from app.detection.detector import auto_device
from app.live_engine import LiveEngineManager, LiveStreamSession
from app.live_sync import CameraSyncManager
from app.schemas.violation_event import (
    BoundingBox,
    Detection as SchemaDetection,
    Evidence,
    FrameResolution,
    ViolationEvent,
    ViolationItem,
)
from app.video import video_reader as video_reader_mod

prod_server = importlib.import_module("app.server")
prod_app = prod_server.app
test_ui_server = importlib.import_module("test-ui.server")

_PRIV_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PUB_PEM = _PRIV_KEY.public_key().public_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PublicFormat.SubjectPublicKeyInfo,
).decode("utf-8")


def _b64u(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _mint_jwt(
    *,
    role: str = "SAFETY_MANAGER",
    permissions: list[str] | None = None,
    site_id: str | None = "0199a001-0000-7000-8000-000000000010",
    purpose: str | None = "ACCESS",
    exp_offset: int = 3600,
) -> str:
    header = {"alg": "RS256", "typ": "JWT", "kid": "issue3-k1"}
    payload: dict = {
        "sub": "0199a001-0000-7000-8000-000000000099",
        "id": "0199a001-0000-7000-8000-000000000099",
        "role": role,
        "exp": int(time.time()) + exp_offset,
    }
    if permissions is not None:
        payload["permissions"] = permissions
    if site_id is not None:
        payload["siteId"] = site_id
    if purpose is not None:
        payload["purpose"] = purpose

    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _PRIV_KEY.sign(
        f"{h_b64}.{p_b64}".encode("ascii"),
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    return f"{h_b64}.{p_b64}.{_b64u(sig)}"


def _sample_event() -> ViolationEvent:
    return ViolationEvent(
        cameraCode="CAM-ISS3",
        timestamp="2026-12-04T12:00:00.000Z",
        evidence=Evidence(
            snapshotUrl="http://localhost:9000/ppe-evidences/snap.jpg",
            frameResolution=FrameResolution(width=1280, height=720),
        ),
        detections=[
            SchemaDetection.model_validate(
                {
                    "class": "PERSON",
                    "confidence": 0.92,
                    "box": BoundingBox(x=10.0, y=20.0, width=80.0, height=180.0),
                    "trackId": 1,
                }
            )
        ],
        violations=[
            ViolationItem(violationType="NO_HELMET", severity="HIGH", confidence=0.92)
        ],
    )


@pytest.fixture(autouse=True)
def _restore_globals():
    orig_pub = config.JWT_PUBLIC_KEY
    orig_tok = config.INTERNAL_SERVICE_TOKEN
    orig_gw = config.GATEWAY_INTERNAL_SECRET
    orig_max = le.live_engine_manager.get_max_sessions()
    sync_mgr = prod_server.camera_sync_manager
    orig_mv_id = sync_mgr.active_model_version_id
    orig_loaded_mv_id = sync_mgr._loaded_model_version_id
    orig_poll_mono = sync_mgr._last_model_poll_monotonic
    orig_mv = sync_mgr.active_model_version
    orig_mpath = sync_mgr.active_model_path
    orig_exp_path = sync_mgr.active_model_expected_path
    orig_sync_status = sync_mgr.active_model_sync_status
    orig_sync_msg = sync_mgr.active_model_sync_message

    yield

    le.live_engine_manager.stop_all()
    le.live_engine_manager.set_max_sessions(orig_max)
    config.JWT_PUBLIC_KEY = orig_pub
    config.INTERNAL_SERVICE_TOKEN = orig_tok
    config.GATEWAY_INTERNAL_SECRET = orig_gw
    sync_mgr.active_model_version_id = orig_mv_id
    sync_mgr._loaded_model_version_id = orig_loaded_mv_id
    sync_mgr._last_model_poll_monotonic = orig_poll_mono
    sync_mgr.active_model_version = orig_mv
    sync_mgr.active_model_path = orig_mpath
    sync_mgr.active_model_expected_path = orig_exp_path
    sync_mgr.active_model_sync_status = orig_sync_status
    sync_mgr.active_model_sync_message = orig_sync_msg
    auth_mod.clear_auth_caches()


def test_item1_live_sync_blocks_global_model_override_without_model_manage_or_admin():
    config.JWT_PUBLIC_KEY = _PUB_PEM
    auth_mod.clear_auth_caches()
    client = TestClient(prod_app, base_url="http://localhost")

    mgr_tok = _mint_jwt(role="SAFETY_MANAGER", permissions=["PPE_CAMERA_MANAGE"])
    model_files = sorted(prod_server.MODELS_DIR.glob("*.pt"))
    assert model_files, "Expected at least one .pt file in models/"
    sample_path = f"models/{model_files[0].name}"

    with patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=None), \
         patch("app.live_sync.fetch_internal_active_streams_sync", return_value=[]):
        # Empty sync still allowed for PPE_CAMERA_MANAGE
        res_empty = client.post("/api/live/sync", headers={"Authorization": f"Bearer {mgr_tok}"})
        assert res_empty.status_code == 200

        # Trying to override global AI model must fail 403 for PPE_CAMERA_MANAGE-only user
        before_mv = prod_server.camera_sync_manager.active_model_version_id
        res_escalate = client.post(
            "/api/live/sync",
            headers={"Authorization": f"Bearer {mgr_tok}"},
            json={
                "trigger": EVENT_AI_MODEL_DEPLOYED,
                "versionId": "0199b001-0000-7000-8000-000000000111",
                "modelPath": sample_path,
            },
        )
        assert res_escalate.status_code == 403
        assert prod_server.camera_sync_manager.active_model_version_id == before_mv

        # User with explicit PPE_MODEL_MANAGE + PPE_CAMERA_MANAGE is permitted
        model_mgr_tok = _mint_jwt(
            role="SAFETY_MANAGER",
            permissions=["PPE_CAMERA_MANAGE", "PPE_MODEL_MANAGE"],
        )
        res_ok = client.post(
            "/api/live/sync",
            headers={"Authorization": f"Bearer {model_mgr_tok}"},
            json={
                "trigger": EVENT_AI_MODEL_DEPLOYED,
                "versionId": "0199b001-0000-7000-8000-000000000112",
                "modelPath": sample_path,
            },
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["active_model_version_id"] == "0199b001-0000-7000-8000-000000000112"


def test_items2_3_revoked_empty_permissions_missing_purpose_and_bearer_priority():
    config.JWT_PUBLIC_KEY = _PUB_PEM
    auth_mod.clear_auth_caches()
    client = TestClient(prod_app, base_url="http://localhost")

    # Item 2a: explicit permissions: [] must NOT restore fallback role permissions
    revoked_tok = _mint_jwt(role="SAFETY_MANAGER", permissions=[])
    res_revoked = client.get("/api/live/sessions", headers={"Authorization": f"Bearer {revoked_tok}"})
    assert res_revoked.status_code == 403

    # Item 2b: missing purpose claim must fail-closed with 401
    no_purpose_tok = _mint_jwt(role="ADMIN", permissions=None, purpose=None)
    res_no_purpose = client.get("/api/live/sessions", headers={"Authorization": f"Bearer {no_purpose_tok}"})
    assert res_no_purpose.status_code == 401

    # Item 3: Authorization Bearer header must win over stale/expired accessToken cookie
    expired_cookie_tok = _mint_jwt(role="SAFETY_OFFICER", exp_offset=-600)
    fresh_bearer_tok = _mint_jwt(role="SAFETY_OFFICER", permissions=["PPE_CAMERA_READ"], exp_offset=600)
    client.cookies.set("accessToken", expired_cookie_tok)
    try:
        res_bearer_wins = client.get(
            "/api/live/sessions",
            headers={"Authorization": f"Bearer {fresh_bearer_tok}"},
        )
        assert res_bearer_wins.status_code == 200
    finally:
        client.cookies.clear()


def test_item4_periodic_model_poll_updates_when_model_changes(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    v1_path = models_dir / "yolo-v1.pt"
    v2_path = models_dir / "yolo-v2.pt"
    v1_path.write_bytes(b"v1")
    v2_path.write_bytes(b"v2")

    v1_uuid = "0199b001-0000-7000-8000-000000000201"
    v2_uuid = "0199b001-0000-7000-8000-000000000202"

    mgr = LiveEngineManager(max_sessions=2)
    sync_mgr = CameraSyncManager(
        manager=mgr,
        dispatch_enabled=False,
        sync_interval_s=5.0,
        models_dir=models_dir,
        enable_reporting_sync=True,
        model_poll_interval_s=0.01,
    )

    state = {"active": {"id": v1_uuid, "version": "1.0.0", "modelPath": "models/yolo-v1.pt"}}
    with patch("app.live_sync.fetch_internal_active_model_version_sync", side_effect=lambda: state["active"]), \
         patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=None), \
         patch("app.live_sync.fetch_internal_active_streams_sync", return_value=[]):
        sync_mgr.sync_once()
        assert sync_mgr.active_model_version_id == v1_uuid
        assert Path(sync_mgr.active_model_path).resolve() == v1_path.resolve()

        # Polling same model again is a no-op
        unchanged = sync_mgr.sync_active_model_once()
        assert unchanged is not None
        assert unchanged["applied"] is False
        assert unchanged["reason"] == "unchanged"

        # Now Reporting deploys v2 while HTTP hot-sync missed it -> sync_once polls and picks up v2
        state["active"] = {"id": v2_uuid, "version": "2.0.0", "modelPath": "models/yolo-v2.pt"}
        time.sleep(0.03)
        sync_mgr.sync_once()
        assert sync_mgr.active_model_version_id == v2_uuid
        assert Path(sync_mgr.active_model_path).resolve() == v2_path.resolve()


def test_items5_10c_sandbox_accepts_cooldown_confidence_and_60s_confirm():
    client = TestClient(test_ui_server.app)
    with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
        res_ok = client.post(
            "/api/live/start",
            json={
                "camera_id": "CAM-SBX",
                "source": "0",
                "confidence_threshold": 0.65,
                "cooldown_s": 45.0,
                "confirmation_duration_s": 45.0,
                "confirmation_duration_vest_s": 55.0,
                "confirmation_duration_restricted_s": 50.0,
            },
        )
        assert res_ok.status_code == 200, res_ok.text
        sess = le.live_engine_manager.get_session("CAM-SBX")
        assert sess is not None
        assert sess.confidence_threshold == 0.65
        assert sess.cooldown_s == 45.0
        assert sess.confirmation_duration_s == 45.0
        assert sess.confirmation_duration_vest_s == 55.0
        assert sess.confirmation_duration_restricted_s == 50.0

    res_too_high = client.post(
        "/api/live/start",
        json={"camera_id": "CAM-SBX2", "source": "0", "confirmation_duration_s": 61.0},
    )
    assert res_too_high.status_code == 422


def test_item6_weights_missing_and_unmanaged_keep_original_model_version_id(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    v1_path = models_dir / "yolo-v1.pt"
    v2_path = models_dir / "yolo-v2.pt"
    custom_path = models_dir / "custom.pt"
    v1_path.write_bytes(b"v1")
    v2_path.write_bytes(b"v2")
    custom_path.write_bytes(b"custom")

    v1_uuid = "0199b001-0000-7000-8000-000000000301"
    v2_uuid = "0199b001-0000-7000-8000-000000000302"
    v_missing_uuid = "0199b001-0000-7000-8000-000000000303"

    mgr = LiveEngineManager(max_sessions=4)
    sync_mgr = CameraSyncManager(manager=mgr, dispatch_enabled=False, models_dir=models_dir)
    assert isinstance(sync_mgr._sync_lock, type(threading.RLock()))

    managed_sess = LiveStreamSession(
        camera_id="CAM-MANAGED",
        camera_uuid="0199a001-0000-7000-8000-000000000311",
        source="0",
        model_path=str(v1_path),
        model_version_id=v1_uuid,
        managed=True,
        dispatch_enabled=False,
    )
    managed_sess.status = "running"
    unmanaged_sess = LiveStreamSession(
        camera_id="CAM-CUSTOM",
        source="0",
        model_path=str(custom_path),
        model_version_id=None,
        managed=False,
        dispatch_enabled=False,
    )
    unmanaged_sess.status = "running"

    with mgr._lock:
        mgr._sessions["CAM-MANAGED"] = managed_sess
        mgr._sessions["CAM-CUSTOM"] = unmanaged_sess

    try:
        # Missing weights must NOT rewrite managed or unmanaged session model_version_id
        miss_res = sync_mgr.apply_deployed_model_sync(
            version_id=v_missing_uuid,
            version="9.9.9",
            model_path="models/missing.pt",
        )
        assert miss_res["status"] == "weights_missing"
        assert managed_sess.model_version_id == v1_uuid
        assert unmanaged_sess.model_version_id is None

        # Valid v2 weights reload managed session cleanly without touching unmanaged session
        with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
            ok_res = sync_mgr.apply_deployed_model_sync(
                version_id=v2_uuid,
                version="2.0.0",
                model_path="models/yolo-v2.pt",
            )
        assert ok_res["status"] == "synced"
        assert mgr.get_session("CAM-MANAGED").model_version_id == v2_uuid
        assert Path(mgr.get_session("CAM-MANAGED").model_path).resolve() == v2_path.resolve()
        assert unmanaged_sess.model_version_id is None
        assert Path(unmanaged_sess.model_path).resolve() == custom_path.resolve()
    finally:
        mgr.stop_all()


def test_weights_missing_cold_start_live_start_and_no_repeated_poll_warning(tmp_path: Path, caplog):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    v1_path = models_dir / "yolo-v1.pt"
    v1_path.write_bytes(b"v1")

    v1_uuid = "0199b001-0000-7000-8000-000000000401"
    v_missing_uuid = "0199b001-0000-7000-8000-000000000402"
    cam_uuid = "0199a001-0000-7000-8000-000000000411"

    # (a) Cold-start with weights_missing: loaded_model_version_id stays None, telemetry omits v_missing_uuid
    mgr = LiveEngineManager(max_sessions=4)
    sync_mgr = CameraSyncManager(
        manager=mgr,
        dispatch_enabled=False,
        models_dir=models_dir,
        telemetry_enabled=True,
    )
    sess = LiveStreamSession(
        camera_id="CAM-COLD",
        camera_uuid=cam_uuid,
        source="0",
        model_version_id=None,
        managed=True,
        dispatch_enabled=False,
    )
    sess._telemetry_frames_delta = 10
    with mgr._lock:
        mgr._sessions["CAM-COLD"] = sess

    cold_res = sync_mgr.apply_deployed_model_sync(
        version_id=v_missing_uuid,
        version="9.0.0",
        model_path="models/missing.pt",
    )
    assert cold_res["status"] == "weights_missing"
    assert sync_mgr.active_model_version_id == v_missing_uuid
    assert sync_mgr.loaded_model_version_id is None

    pushed_payloads: list[dict] = []
    with patch(
        "app.live_sync.push_ai_performance_telemetry_sync",
        side_effect=lambda payload: pushed_payloads.append(payload) or True,
    ):
        flushed = sync_mgr.flush_telemetry_once(force=True)
    assert flushed["pushed"] == 1
    assert "modelVersionId" not in pushed_payloads[0]

    # (c) Poll while weights_missing does not repeat WARNING or re-apply; auto-loads once file appears
    caplog.set_level(logging.WARNING, logger="live_sync")
    active_payload = {
        "id": v_missing_uuid,
        "version": "9.0.0",
        "modelPath": "models/missing.pt",
    }
    with patch("app.live_sync.fetch_internal_active_model_version_sync", return_value=active_payload):
        caplog.clear()
        poll_same = sync_mgr.sync_active_model_once()
        assert poll_same is not None
        assert poll_same["applied"] is False
        assert poll_same["reason"] == "unchanged"
        assert not [r for r in caplog.records if "weights_missing" in r.message or "not available locally" in r.message]

        missing_file = models_dir / "missing.pt"
        missing_file.write_bytes(b"v-missing-arrived")
        poll_recovered = sync_mgr.sync_active_model_once()
        assert poll_recovered is not None
        assert poll_recovered["applied"] is True
        assert poll_recovered["status"] == "synced"
        assert sync_mgr.loaded_model_version_id == v_missing_uuid
        assert Path(sync_mgr.active_model_path).resolve() == missing_file.resolve()

    mgr.stop_all()

    # (b) POST /api/live/start (without explicit model) keeps loaded_model_version_id after weights_missing
    config.JWT_PUBLIC_KEY = _PUB_PEM
    auth_mod.clear_auth_caches()
    client = TestClient(prod_app, base_url="http://localhost")
    model_files = sorted(prod_server.MODELS_DIR.glob("*.pt"))
    assert model_files
    sample_path = f"models/{model_files[0].name}"

    prod_sync_mgr = prod_server.camera_sync_manager
    ok_prod = prod_sync_mgr.apply_deployed_model_sync(
        version_id=v1_uuid,
        version="1.0.0",
        model_path=sample_path,
    )
    assert ok_prod["status"] == "synced"
    assert prod_sync_mgr.loaded_model_version_id == v1_uuid

    miss_prod = prod_sync_mgr.apply_deployed_model_sync(
        version_id=v_missing_uuid,
        version="9.9.9",
        model_path="models/still-missing.pt",
    )
    assert miss_prod["status"] == "weights_missing"
    assert prod_sync_mgr.active_model_version_id == v_missing_uuid
    assert prod_sync_mgr.loaded_model_version_id == v1_uuid

    mgr_tok = _mint_jwt(role="SAFETY_MANAGER", permissions=["PPE_CAMERA_MANAGE"])
    with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
        start_res = client.post(
            "/api/live/start",
            headers={"Authorization": f"Bearer {mgr_tok}"},
            json={"camera_id": "CAM-KEEP-V1", "source": "0"},
        )
    assert start_res.status_code == 200, start_res.text
    started_sess = le.live_engine_manager.get_session("CAM-KEEP-V1")
    assert started_sess is not None
    assert started_sess.model_version_id == v1_uuid


def test_item7_flush_offline_buffer_sync_false_publishes_before_delete(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "buf.db"
    monkeypatch.setenv("OFFLINE_BUFFER_DB", str(db_path))
    monkeypatch.setattr(offline_buffer_mod, "DB_PATH", offline_buffer_mod._DEFAULT_DB_PATH)

    offline_buffer_mod.save_event(_sample_event())
    assert offline_buffer_mod.pending_count() == 1

    # When Kafka fails under sync=False, HTTP batch fallback publishes before deleting
    with patch.object(events_mod, "publish_violation", side_effect=RuntimeError("kafka down")), \
         patch.object(events_mod, "publish_batch_sync", return_value={"ok": True}) as mock_batch:
        flushed = events_mod.flush_offline_buffer(sync=False)
        assert flushed == 1
        assert mock_batch.call_count == 1
        assert offline_buffer_mod.pending_count() == 0

    # Transient failure must preserve offline event (never delete un-dispatched events)
    offline_buffer_mod.save_event(_sample_event())
    with patch.object(events_mod, "publish_violation", side_effect=RuntimeError("kafka down")), \
         patch.object(events_mod, "publish_batch_sync", side_effect=httpx.ConnectError("offline")):
        flushed_fail = events_mod.flush_offline_buffer(sync=False)
        assert flushed_fail == 0
        assert offline_buffer_mod.pending_count() == 1


def test_item8_unmanaged_session_cannot_spoof_camera_uuid_telemetry():
    spoof_uuid = "0199a001-0000-7000-8000-000000000888"
    unmanaged = LiveStreamSession(
        camera_id=spoof_uuid,
        camera_uuid=None,
        source="0",
        managed=False,
        dispatch_enabled=False,
    )
    unmanaged._telemetry_frames_delta = 15
    assert unmanaged.drain_telemetry_batch() is None

    verified_sess = LiveStreamSession(
        camera_id="CAM-MANAGED-UUID",
        camera_uuid=spoof_uuid,
        source="0",
        managed=True,
        dispatch_enabled=False,
    )
    verified_sess._telemetry_frames_delta = 15
    drained = verified_sess.drain_telemetry_batch()
    assert drained is not None
    assert drained[0]["cameraId"] == spoof_uuid


def test_item9_live_sync_hot_reload_is_non_blocking(tmp_path: Path):
    config.INTERNAL_SERVICE_TOKEN = "nonblock-m2m-token-32-chars-minimum"
    auth_mod.clear_auth_caches()

    client = TestClient(prod_app, base_url="http://localhost")
    model_files = sorted(prod_server.MODELS_DIR.glob("*.pt"))
    assert model_files
    sample_path = f"models/{model_files[0].name}"

    for idx in range(2):
        sess = LiveStreamSession(
            camera_id=f"CAM-SLOW-{idx}",
            source="0",
            model_path="models/old-v0.pt",
            managed=True,
            dispatch_enabled=False,
        )
        sess.status = "running"
        sess.stop = lambda: time.sleep(0.45)  # type: ignore[method-assign]
        with le.live_engine_manager._lock:
            le.live_engine_manager._sessions[sess.camera_id] = sess

    with patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=None), \
         patch("app.live_sync.fetch_internal_active_streams_sync", return_value=[]), \
         patch("app.live_engine.VideoReader"), \
         patch("app.live_engine.Detector"):
        t0 = time.monotonic()
        res = client.post(
            "/api/live/sync",
            headers={"x-internal-service-token": "nonblock-m2m-token-32-chars-minimum"},
            json={
                "trigger": EVENT_AI_MODEL_DEPLOYED,
                "versionId": "0199b001-0000-7000-8000-000000000909",
                "modelPath": sample_path,
            },
        )
        elapsed = time.monotonic() - t0
        assert res.status_code == 200
        assert elapsed < 0.4, f"Expected non-blocking POST /api/live/sync (<0.4s), took {elapsed:.2f}s"
        # Wait briefly for background reload thread to finish cleanly before teardown
        time.sleep(1.1)


@pytest.mark.anyio
async def test_items10ab_system_default_headers_and_auto_device_cuda(monkeypatch):
    config.INTERNAL_SERVICE_TOKEN = "m2m-secret-for-default-rules-32c"
    config.GATEWAY_INTERNAL_SECRET = "gw-secret-for-default-rules"
    captured_headers: dict[str, str] = {}

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": {"confidenceThreshold": 0.77, "cooldownDuration": 25}}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, _url: str, headers: dict[str, str]):
            captured_headers.update({k.lower(): v for k, v in headers.items()})
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    rules = await fetch_system_default_rules()
    assert rules.confidence == 0.77
    assert captured_headers.get("x-internal-service-token") == "m2m-secret-for-default-rules-32c"
    assert captured_headers.get("x-gateway-secret") == "gw-secret-for-default-rules"

    with patch("app.detection.detector.torch.cuda.is_available", return_value=True), \
         patch("app.detection.detector.torch.backends.mps.is_available", return_value=False):
        assert auto_device() == "cuda"


def test_tls_ca_cert_config_and_http_redirect_ssrf_protection(monkeypatch):
    # 1. Dockerfile includes ca-certificates and SSL_CERT_FILE env
    dockerfile_text = (Path(__file__).resolve().parent.parent / "Dockerfile").read_text(encoding="utf-8")
    assert "ca-certificates" in dockerfile_text
    assert "ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt" in dockerfile_text

    # 2. _ensure_ssl_cert_file replaces missing path with valid CA file (e.g., certifi)
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent/pki/tls/cert.pem")
    resolved_ca = video_reader_mod._ensure_ssl_cert_file()
    assert resolved_ca is not None
    assert Path(resolved_ca).is_file()
    assert os.environ.get("SSL_CERT_FILE") == resolved_ca

    # 3. Redirect SSRF: HTTP 302 redirecting to AWS metadata IP must raise VideoSourceError BEFORE cv2.VideoCapture
    def _mock_dns(host: str, *_args, **_kwargs):
        if host == "public-cdn.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        if host == "cdn2.example.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.35", 0))]
        raise socket.gaierror(f"Unexpected DNS lookup for {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _mock_dns)

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "public-cdn.example":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        if request.url.host == "cdn2.example.com":
            return httpx.Response(200, content=b"")
        return httpx.Response(404)

    monkeypatch.setattr(
        "app.video.stream_security._build_redirect_http_client",
        lambda timeout_s=4.0: httpx.Client(
            transport=httpx.MockTransport(_redirect_handler),
            follow_redirects=False,
        ),
    )

    with patch("app.video.video_reader.cv2.VideoCapture") as mock_cap:
        vr_bad = video_reader_mod.VideoReader("https://public-cdn.example/video.mp4", resolve_youtube=False)
        with pytest.raises(video_reader_mod.VideoSourceError):
            vr_bad.open()
        mock_cap.assert_not_called()

        # Public non-redirect HTTPS resolves cleanly to cv2.VideoCapture
        mock_inst = MagicMock()
        mock_inst.isOpened.return_value = True
        mock_cap.return_value = mock_inst
        vr_ok = video_reader_mod.VideoReader("https://cdn2.example.com/safe.mp4", resolve_youtube=False)
        vr_ok.open()
        mock_cap.assert_called_once()
        vr_ok.release()
