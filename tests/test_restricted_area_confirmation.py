"""
Thời gian xác nhận Vùng cấm độc lập (restrictedAreaConfirmationDuration).

Kiểm tra:
1. LiveStreamSession dùng thời gian Vùng cấm riêng (độc lập với Mũ) trong duration_map.
2. Khi chưa cấu hình (None) -> theo thời gian xác nhận Mũ một cách động (kể cả sau update_config).
3. live_sync truyền đúng giá trị từ Safety Rules (có / thiếu trường) và giữ nguyên khi Site Service gián đoạn.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from app.clients.backend_client import SafetyRulesConfig
from app.constants import (
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
    VIOLATION_RESTRICTED_AREA,
)
from app.live_engine import (
    MIN_CONFIRMATION_DURATION_S,
    LiveEngineManager,
    LiveStreamSession,
)
from app.live_sync import CameraSyncManager
from app.rules.confirmation import ViolationConfirmation
from app.rules.deduplication import ViolationDeduplicator


def _run_one_ai_step(session: LiveStreamSession) -> ViolationConfirmation:
    confirmation = ViolationConfirmation(duration_s=9.0, duration_map={})
    dedup = ViolationDeduplicator(camera_id=session.camera_id, cooldown_s=30.0)
    detector = MagicMock()
    detector.detect.return_value = []
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    session._process_ai_step(1, frame, 0.0, detector, confirmation, dedup, [])
    return confirmation


def test_live_session_restricted_confirmation_independent_from_helmet():
    session = LiveStreamSession(
        camera_id="CAM-RA-IND",
        source=0,
        confirmation_duration_s=3.0,
        confirmation_duration_vest_s=4.0,
        confirmation_duration_restricted_s=1.0,
        dispatch_enabled=False,
    )
    assert session.confirmation_duration_s == 3.0
    assert session.confirmation_duration_restricted_s == 1.0

    confirmation = _run_one_ai_step(session)
    assert confirmation.duration_map == {
        VIOLATION_NO_HELMET: 3.0,
        VIOLATION_NO_VEST: 4.0,
        VIOLATION_RESTRICTED_AREA: 1.0,
    }
    assert confirmation.get_duration(VIOLATION_RESTRICTED_AREA) == 1.0
    assert confirmation.get_duration(VIOLATION_NO_HELMET) == 3.0

    active = session.get_active_config()
    assert active["confirmation_duration_s"] == 3.0
    assert active["confirmation_duration_restricted_s"] == 1.0

    # Đổi Mũ không ảnh hưởng Vùng cấm đã cấu hình riêng
    session.update_config(confirmation_duration_s=6.0)
    assert session.confirmation_duration_restricted_s == 1.0
    assert _run_one_ai_step(session).duration_map[VIOLATION_RESTRICTED_AREA] == 1.0


def test_live_session_restricted_confirmation_none_follows_helmet_dynamically():
    session = LiveStreamSession(
        camera_id="CAM-RA-DYN",
        source=0,
        confirmation_duration_s=3.0,
        dispatch_enabled=False,
    )
    assert session.confirmation_duration_restricted_s == 3.0
    assert session.get_active_config()["confirmation_duration_restricted_s"] == 3.0

    session.update_config(confirmation_duration_s=5.0)
    assert session.confirmation_duration_restricted_s == 5.0
    assert session.get_active_config()["confirmation_duration_restricted_s"] == 5.0
    assert _run_one_ai_step(session).duration_map[VIOLATION_RESTRICTED_AREA] == 5.0

    # Cấu hình riêng qua update_config -> độc lập từ đây
    session.update_config(confirmation_duration_restricted_s=1.5)
    session.update_config(confirmation_duration_s=7.0)
    assert session.confirmation_duration_restricted_s == 1.5
    assert _run_one_ai_step(session).duration_map == {
        VIOLATION_NO_HELMET: 7.0,
        VIOLATION_NO_VEST: session.confirmation_duration_vest_s,
        VIOLATION_RESTRICTED_AREA: 1.5,
    }


def test_live_session_restricted_confirmation_clamped_to_minimum():
    session = LiveStreamSession(
        camera_id="CAM-RA-MIN",
        source=0,
        confirmation_duration_restricted_s=0.1,
        dispatch_enabled=False,
    )
    assert session.confirmation_duration_restricted_s == MIN_CONFIRMATION_DURATION_S
    session.update_config(confirmation_duration_restricted_s=0.0)
    assert session.confirmation_duration_restricted_s == MIN_CONFIRMATION_DURATION_S


def test_recent_violation_fallback_duration_uses_restricted_value():
    session = LiveStreamSession(
        camera_id="CAM-RA-REC",
        source=0,
        confirmation_duration_s=3.0,
        confirmation_duration_restricted_s=1.25,
        dispatch_enabled=False,
    )
    ev = SimpleNamespace(
        event_id="ev-ra-1",
        person_track_id=1,
        canonical_person_id=1,
        violation_type=VIOLATION_RESTRICTED_AREA,
        start_t=0.0,
        confirmed_t=1.25,
        duration_s=None,
        reference_type="START",
    )
    session._record_violation(ev, None, "test", 1.0)
    assert session.recent_violations[-1]["duration_s"] == 1.25


def test_manager_start_session_passes_restricted_confirmation_and_updates_existing():
    mgr = LiveEngineManager(max_sessions=2)
    with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
        try:
            sess = mgr.start_session(
                camera_id="CAM-RA-MGR",
                source="0",
                confirmation_duration_s=3.0,
                confirmation_duration_restricted_s=1.0,
                dispatch_enabled=False,
            )
            assert sess.confirmation_duration_restricted_s == 1.0

            same = mgr.start_session(
                camera_id="CAM-RA-MGR",
                source="0",
                confirmation_duration_s=3.0,
                confirmation_duration_restricted_s=2.5,
                dispatch_enabled=False,
            )
            assert same is sess
            assert sess.confirmation_duration_restricted_s == 2.5
        finally:
            mgr.stop_all()


def _sync_with_rules(sync_mgr: CameraSyncManager, cameras, rules) -> None:
    with patch("app.live_sync.fetch_dynamic_live_max_sessions_sync", return_value=4), \
         patch("app.live_sync.fetch_internal_active_streams_sync", return_value=cameras), \
         patch("app.live_sync.fetch_effective_rules_sync", return_value=rules), \
         patch("app.live_sync.pending_count", return_value=0):
        sync_mgr.sync_once()


def _fake_camera(code: str, cam_suffix: str):
    return [
        {
            "id": f"0199a001-0000-7000-8000-0000000000{cam_suffix}",
            "siteId": "0199a001-0000-7000-8000-0000000000aa",
            "code": code,
            "streamUrl": "rtsp://u:p@10.0.0.50/s",
            "config": {"captureFps": 10},
        }
    ]


def test_live_sync_passes_restricted_confirmation_from_rules_and_preserves_on_outage():
    mgr = LiveEngineManager(max_sessions=4)
    sync_mgr = CameraSyncManager(manager=mgr, dispatch_enabled=False, sync_interval_s=15.0)
    cameras = _fake_camera("CAM-RA-SYNC", "c1")
    rules = SafetyRulesConfig(
        confidence=0.7,
        helmet_confirmation_s=3.0,
        vest_confirmation_s=4.0,
        restricted_area_confirmation_s=1.0,
        enable_restricted_area=True,
    )

    with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
        try:
            _sync_with_rules(sync_mgr, cameras, rules)
            sess = mgr.get_session("CAM-RA-SYNC")
            assert sess is not None
            assert sess.confirmation_duration_s == 3.0
            assert sess.confirmation_duration_restricted_s == 1.0

            # Site Service gián đoạn -> giữ nguyên giá trị đang chạy
            _sync_with_rules(sync_mgr, cameras, None)
            sess_after = mgr.get_session("CAM-RA-SYNC")
            assert sess_after is not None
            assert sess_after.confirmation_duration_restricted_s == 1.0
        finally:
            mgr.stop_all()


def test_live_sync_missing_restricted_confirmation_falls_back_to_helmet():
    mgr = LiveEngineManager(max_sessions=4)
    sync_mgr = CameraSyncManager(manager=mgr, dispatch_enabled=False, sync_interval_s=15.0)
    cameras = _fake_camera("CAM-RA-LEGACY", "c2")
    # Rules kiểu cũ (không có thuộc tính restricted_area_confirmation_s)
    legacy_rules = SimpleNamespace(
        confidence=0.7,
        helmet_confirmation_s=3.5,
        vest_confirmation_s=4.0,
        cooldown_s=30,
        enable_no_helmet=True,
        enable_no_vest=True,
        enable_restricted_area=True,
        restricted_areas=[],
    )

    with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
        try:
            _sync_with_rules(sync_mgr, cameras, legacy_rules)
            sess = mgr.get_session("CAM-RA-LEGACY")
            assert sess is not None
            assert sess.confirmation_duration_s == 3.5
            assert sess.confirmation_duration_restricted_s == 3.5
        finally:
            mgr.stop_all()
