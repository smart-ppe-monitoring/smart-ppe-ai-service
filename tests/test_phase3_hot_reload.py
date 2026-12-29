"""Kiểm thử GĐ 3 — Selective Hot-Reload, Per-Rule Cooldown, Redis RESP2 Subscriber, Per-Camera Model Override & Kafka Key."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.clients.backend_client import SafetyRulesConfig, _parse_safety_rules_payload
from app.constants import (
    KAFKA_TOPIC_VIOLATION,
    REDIS_CHANNEL_AI_MODEL_DEPLOYED,
    REDIS_CHANNEL_CATALOG_UPDATED,
    REDIS_CHANNEL_RULES_UPDATED,
    SCHEMA_VERSION,
    VIOLATION_FIRE_SMOKE,
    VIOLATION_NO_GLOVES,
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
)
from app.detection.adapter import Detection
from app.events.hot_reload_subscriber import HotReloadSubscriber
from app.events import kafka_publisher
from app.live_engine import LiveEngineManager, LiveStreamSession
from app.live_sync import CameraSyncManager
from app.main import _build_violation_event
from app.rules.catalog import rule_catalog_registry
from app.rules.confirmation import ViolationConfirmation
from app.rules.deduplication import ViolationDeduplicator, ViolationEvent as DedupEvent
from app.rules.safety import COMPLIANT, VIOLATION_CANDIDATE, PersonState


def test_confirmation_selective_reset_rules_preserves_other_streaks_and_compliant_frames():
    """reset_rules(['NO_HELMET']) chỉ xóa streak NO_HELMET, giữ nguyên NO_VEST, NO_GLOVES và ảnh tuân thủ."""
    c = ViolationConfirmation(
        duration_map={
            VIOLATION_NO_HELMET: 2.0,
            VIOLATION_NO_VEST: 4.0,
            VIOLATION_NO_GLOVES: 3.0,
        },
        grace_period_s=0.0,
    )
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    # Lưu ảnh tuân thủ của track 99
    c.update(0.0, [PersonState(99, COMPLIANT)], frame=frame)
    assert 99 in c._compliant_frames

    # Track 1 bắt đầu thiếu cả mũ, áo và găng tay từ t=0 -> t=1.5 trong khi track 99 vẫn tuân thủ trong khung
    for t in (0.0, 0.5, 1.0, 1.5):
        c.update(
            t,
            [
                PersonState(99, COMPLIANT),
                PersonState(1, VIOLATION_CANDIDATE, [VIOLATION_NO_HELMET, VIOLATION_NO_VEST, VIOLATION_NO_GLOVES]),
            ],
            frame=frame,
        )

    assert (1, VIOLATION_NO_HELMET) in c._streaks
    assert (1, VIOLATION_NO_VEST) in c._streaks
    assert (1, VIOLATION_NO_GLOVES) in c._streaks

    # Hot-reload chỉ thay đổi NO_HELMET -> chỉ reset NO_HELMET
    removed = c.reset_rules([VIOLATION_NO_HELMET])
    assert removed == 1
    assert (1, VIOLATION_NO_HELMET) not in c._streaks
    assert (1, VIOLATION_NO_VEST) in c._streaks and c._streaks[(1, VIOLATION_NO_VEST)][1] == pytest.approx(1.5)
    assert (1, VIOLATION_NO_GLOVES) in c._streaks and c._streaks[(1, VIOLATION_NO_GLOVES)][1] == pytest.approx(1.5)
    # Ảnh tuân thủ của track 99 vẫn nguyên vẹn
    assert 99 in c._compliant_frames


def test_deduplicator_per_rule_cooldown_map():
    """Mỗi loại quy tắc áp dụng cooldown độc lập (FIRE_SMOKE=15s, NO_HELMET=30s, NO_GLOVES=45s)."""
    dedup = ViolationDeduplicator(
        camera_id="CAM-CD-01",
        cooldown_s=30.0,
        cooldown_map={
            VIOLATION_FIRE_SMOKE: 15.0,
            VIOLATION_NO_HELMET: 30.0,
            VIOLATION_NO_GLOVES: 45.0,
        },
    )
    det_p = [Detection("person", 0.9, (100, 100, 200, 400), track_id=1)]

    def _ev(vt: str, t: float):
        return MagicMock(
            person_track_id=1,
            violation_type=vt,
            start_t=t - 1.0,
            confirmed_t=t,
            duration_s=1.0,
            reference_frame=None,
            reference_bbox=None,
            reference_type="COMPLIANT",
            violation_bbox=None,
            violation_confidence=None,
            extra=None,
        )

    assert len(dedup.filter([_ev(VIOLATION_FIRE_SMOKE, 10.0), _ev(VIOLATION_NO_GLOVES, 10.0)], det_p, 10.0)) == 2
    # Sau 16s: FIRE_SMOKE (15s) được phát lại, NO_GLOVES (45s) vẫn bị chặn
    res_26 = dedup.filter([_ev(VIOLATION_FIRE_SMOKE, 26.0), _ev(VIOLATION_NO_GLOVES, 26.0)], det_p, 26.0)
    assert [e.violation_type for e in res_26] == [VIOLATION_FIRE_SMOKE]
    # Sau 46s kể từ t=10 (t=56): NO_GLOVES được phát lại
    res_56 = dedup.filter([_ev(VIOLATION_NO_GLOVES, 56.0)], det_p, 56.0)
    assert [e.violation_type for e in res_56] == [VIOLATION_NO_GLOVES]


def test_live_session_update_config_queues_only_changed_rule_resets():
    """LiveStreamSession.update_config chỉ đưa đúng các rule có thay đổi vào _pending_rule_resets."""
    sess = LiveStreamSession(
        camera_id="CAM-HOT-01",
        source="dummy.mp4",
        confirmation_duration_s=2.0,
        confirmation_duration_vest_s=4.0,
        confirmation_duration_restricted_s=2.0,
    )
    # Chỉ thay đổi thời gian xác nhận Mũ (2.0 -> 5.0)
    changed = sess.update_config(confirmation_duration_s=5.0)
    assert changed == {VIOLATION_NO_HELMET}
    assert sess._pending_rule_resets == {VIOLATION_NO_HELMET}

    # Cập nhật lại đúng giá trị y hệt -> không có rule nào bị reset
    sess._pending_rule_resets.clear()
    changed_none = sess.update_config(confirmation_duration_s=5.0)
    assert changed_none == set()
    assert sess._pending_rule_resets == set()


def test_hot_reload_subscriber_redis_resp2_loopback():
    """Kiểm chứng client RESP2 thuần socket: AUTH, SUBSCRIBE và nhận message ppe.rules.updated & ppe.catalog.updated."""
    received_rules: list[dict] = []
    received_catalog: list[dict] = []
    received_model: list[dict] = []
    auth_seen = threading.Event()
    sub_seen = threading.Event()
    done_event = threading.Event()

    def _resp_array(*parts: str) -> bytes:
        chunks = [f"*{len(parts)}\r\n".encode("ascii")]
        for p in parts:
            raw = p.encode("utf-8")
            chunks.append(f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n")
        return b"".join(chunks)

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    port = server_sock.getsockname()[1]
    server_sock.listen(1)

    def _mock_redis_server():
        conn, _ = server_sock.accept()
        with conn:
            conn.settimeout(3.0)
            data = b""
            while b"SUBSCRIBE" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
                if b"AUTH" in data and not auth_seen.is_set():
                    auth_seen.set()
                    conn.sendall(b"+OK\r\n")
            if b"SUBSCRIBE" in data:
                sub_seen.set()
                conn.sendall(
                    _resp_array("message", REDIS_CHANNEL_RULES_UPDATED, json.dumps({"siteId": "site-1", "cameraId": "cam-1"}))
                )
                conn.sendall(
                    _resp_array("message", REDIS_CHANNEL_CATALOG_UPDATED, json.dumps({"action": "CREATED", "code": "NO_GLOVES"}))
                )
                conn.sendall(
                    _resp_array("message", REDIS_CHANNEL_AI_MODEL_DEPLOYED, json.dumps({"version": "2.0.0", "modelPath": "models/v2.pt"}))
                )
                done_event.wait(timeout=3.0)

    srv_thread = threading.Thread(target=_mock_redis_server, daemon=True)
    srv_thread.start()

    sub = HotReloadSubscriber(
        on_rules_updated=lambda p: received_rules.append(p),
        on_catalog_updated=lambda p: received_catalog.append(p),
        on_model_deployed=lambda p: received_model.append(p),
        redis_enabled=True,
        kafka_enabled=False,
        redis_endpoint=("127.0.0.1", port, "testpass"),
        socket_timeout_s=0.3,
    )
    sub.start()
    try:
        deadline = time.time() + 3.0
        while time.time() < deadline and not (received_rules and received_catalog and received_model):
            time.sleep(0.05)
        assert auth_seen.is_set()
        assert sub_seen.is_set()
        assert received_rules == [{"siteId": "site-1", "cameraId": "cam-1"}]
        assert received_catalog == [{"action": "CREATED", "code": "NO_GLOVES"}]
        assert received_model == [{"version": "2.0.0", "modelPath": "models/v2.pt"}]
        st = sub.get_status()
        assert st["events_received"] == 3
    finally:
        done_event.set()
        sub.stop(timeout_s=1.0)
        server_sock.close()


def test_camera_sync_targeted_hot_reload_and_per_camera_model_override(tmp_path: Path):
    """Kiểm chứng:
    1. handle_rules_updated({cameraId}) chỉ gọi effective rules cho đúng 1 camera đích (không poll toàn bộ camera).
    2. modelVersionId/modelPath riêng của Site/Camera được tôn trọng và không bị global deploy ghi đè.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    global_pt = models_dir / "global_v1.pt"
    override_pt = models_dir / "welding_v2.pt"
    global_pt.write_bytes(b"pt-global-v1" * 200)
    override_pt.write_bytes(b"pt-welding-v2" * 200)

    cam1_uuid = "01950000-0000-7000-8000-000000000101"
    cam2_uuid = "01950000-0000-7000-8000-000000000102"
    site_uuid = "01950000-0000-7000-8000-000000000001"
    mv_override_uuid = "01950000-0000-7000-8000-000000000202"
    mv_global_uuid = "01950000-0000-7000-8000-000000000201"

    mgr = LiveEngineManager(max_sessions=8)
    s1 = LiveStreamSession(
        camera_id="CAM-1",
        camera_uuid=cam1_uuid,
        site_id=site_uuid,
        source="rtsp://cam1",
        model_path=str(global_pt),
        model_version_id=mv_global_uuid,
        model_override=False,
        confidence_threshold=0.8,
        confirmation_duration_s=2.0,
        confirmation_duration_vest_s=4.0,
        confirmation_duration_restricted_s=2.0,
        cooldown_s=30.0,
        managed=True,
    )
    s1.status = "running"
    s2 = LiveStreamSession(
        camera_id="CAM-2",
        camera_uuid=cam2_uuid,
        site_id=site_uuid,
        source="rtsp://cam2",
        model_path=str(override_pt),
        model_version_id=mv_override_uuid,
        model_override=True,
        managed=True,
    )
    s2.status = "running"
    mgr._sessions["CAM-1"] = s1
    mgr._sessions["CAM-2"] = s2

    sync_mgr = CameraSyncManager(
        manager=mgr,
        models_dir=models_dir,
        enable_reporting_sync=False,
    )
    sync_mgr.active_model_path = str(global_pt)
    sync_mgr.active_model_version_id = mv_global_uuid
    sync_mgr._loaded_model_version_id = mv_global_uuid

    # 1. Targeted reload cho CAM-1 -> KHÔNG chạm CAM-2, chỉ reset NO_HELMET
    new_rules_cam1 = _parse_safety_rules_payload({
        "confidenceThreshold": 0.75,
        "helmetConfirmationDuration": 5.0,
        "vestConfirmationDuration": 4.0,
        "restrictedAreaConfirmationDuration": 2.0,
        "cooldownDuration": 30,
        "configVersion": 7,
        "ruleConfigs": [
            {"code": "NO_HELMET", "enabled": True, "confirmationSeconds": 5.0, "cooldownSeconds": 30, "minConfidence": 0.8},
            {"code": "NO_VEST", "enabled": True, "confirmationSeconds": 4.0, "cooldownSeconds": 30, "minConfidence": 0.8},
            {"code": "RESTRICTED_AREA", "enabled": True, "confirmationSeconds": 2.0, "cooldownSeconds": 30, "minConfidence": 0.8},
        ],
    })

    with patch("app.live_sync.fetch_effective_rules_sync", return_value=new_rules_cam1) as mock_fetch, \
         patch("app.live_sync.fetch_internal_active_streams_sync") as mock_list_streams:
        res = sync_mgr.handle_rules_updated({"siteId": site_uuid, "cameraId": cam1_uuid})

    mock_list_streams.assert_not_called()
    mock_fetch.assert_called_once_with(camera_id=cam1_uuid, site_id=site_uuid)
    assert res["reloaded_cameras"] == ["CAM-1"]
    assert res["selective_resets"] == {"CAM-1": [VIOLATION_NO_HELMET]}
    assert s1.confirmation_duration_s == 5.0
    assert s1.config_version == 7
    assert s2.confirmation_duration_s == 2.0  # CAM-2 không bị chạm

    # 2. Global model deploy mới -> chỉ reload CAM-1 (model_override=False), KHÔNG ghi đè CAM-2 (model_override=True)
    global_v3 = models_dir / "global_v3.pt"
    global_v3.write_bytes(b"pt-global-v3" * 200)
    reloaded_ids: list[str] = []

    def _fake_start_session(**kwargs):
        reloaded_ids.append(kwargs["camera_id"])
        return s1

    with patch.object(mgr, "start_session", side_effect=_fake_start_session):
        sync_res = sync_mgr.apply_deployed_model_sync(
            version_id="01950000-0000-7000-8000-000000000203",
            version="3.0.0",
            model_path="models/global_v3.pt",
            async_reload=False,
        )
    assert sync_res["applied"] is True
    assert reloaded_ids == ["CAM-1"]


def test_kafka_publisher_sets_camera_partition_key_and_schema_version():
    """Đảm bảo publish_violation đính kèm partition key theo cameraId và schemaVersion=3.0."""
    dedup_ev = DedupEvent(
        event_id="a1b2c3d4e5f6",
        camera_id="CAM-GATE-01",
        person_track_id=1,
        canonical_person_id=1,
        violation_type=VIOLATION_NO_HELMET,
        start_t=1.0,
        confirmed_t=3.0,
        duration_s=2.0,
    )
    contract_ev = _build_violation_event(
        ev=dedup_ev,
        frame_w=1280,
        frame_h=720,
        snapshot_url="http://minio:9000/ppe-evidences/evidences/s/c/1.jpg",
        all_detections=[Detection("person", 0.92, (10, 10, 110, 310), track_id=1)],
        model_name="yolo11s.pt",
        camera_id="01950000-0000-7000-8000-000000000999",
    )

    mock_prod = MagicMock()
    with patch("app.events.kafka_publisher.get_producer", return_value=mock_prod):
        kafka_publisher.publish_violation(contract_ev)

    mock_prod.produce.assert_called_once()
    call_kwargs = mock_prod.produce.call_args.kwargs
    assert call_kwargs["topic"] == KAFKA_TOPIC_VIOLATION
    assert call_kwargs["key"] == b"01950000-0000-7000-8000-000000000999"
    envelope = json.loads(call_kwargs["value"].decode("utf-8"))
    assert envelope["schemaVersion"] == SCHEMA_VERSION


def test_live_api_rules_reload_and_config_patch_with_rule_configs():
    """Kiểm thử endpoint POST /api/live/rules/reload và PATCH /api/live/{id}/config với mảng rule_configs[]."""
    from app import config as ai_cfg
    from app import server as ai_server

    sess = LiveStreamSession(camera_id="CAM-API-01", source="dummy.mp4")
    sess.status = "running"

    with patch.object(ai_cfg, "INTERNAL_SERVICE_TOKEN", "test_internal_token_32chars_minimum_ok"), \
         patch.object(ai_cfg, "GATEWAY_INTERNAL_SECRET", ""), \
         patch.object(ai_server.live_engine_manager, "get_session", return_value=sess), \
         patch.object(
             ai_server.camera_sync_manager,
             "reload_rules_targeted",
             return_value={"reloaded_cameras": ["CAM-API-01"], "model_restarted_cameras": [], "selective_resets": {}, "catalog_reloaded": True},
         ) as mock_reload:
        client = TestClient(ai_server.app, base_url="http://localhost")
        headers = {"x-internal-service-token": "test_internal_token_32chars_minimum_ok"}

        # 1. PATCH /api/live/CAM-API-01/config nhận mảng rule_configs[]
        resp_patch = client.patch(
            "/api/live/CAM-API-01/config",
            headers=headers,
            json={
                "rule_configs": [
                    {"code": "NO_HELMET", "enabled": True, "confirmationSeconds": 3.5, "cooldownSeconds": 25, "minConfidence": 0.75},
                    {"code": "NO_GLOVES", "enabled": True, "confirmationSeconds": 3.0, "cooldownSeconds": 45, "minConfidence": 0.45},
                ]
            },
        )
        assert resp_patch.status_code == 200
        body_patch = resp_patch.json()
        assert "NO_HELMET" in body_patch["selective_reset_rules"]
        assert "NO_GLOVES" in body_patch["selective_reset_rules"]
        assert sess.confirmation_duration_s == 3.5

        # 2. POST /api/live/rules/reload
        resp_reload = client.post(
            "/api/live/rules/reload",
            headers=headers,
            json={"cameraId": "CAM-API-01", "reloadCatalog": True},
        )
        assert resp_reload.status_code == 200
        assert resp_reload.json()["status"] == "reloaded"
        mock_reload.assert_called_once_with(
            site_id=None,
            zone_id=None,
            camera_id="CAM-API-01",
            reload_catalog=True,
        )
