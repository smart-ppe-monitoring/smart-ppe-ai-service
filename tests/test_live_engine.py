"""
Tests for Live Stream AI Engine (app/live_engine.py).

Verifies:
1. YouTube URL recognition, whitelist enforcement, and yt-dlp resolution.
2. Foot-point based Polygon ROI Restricted Area checking (D08.pdf Section 2.6 & Example 5).
3. Integration of Restricted Area in Safety Rule Engine (evaluate_safety).
4. Visualizer rendering of ROI polygons and Restricted Area violations.
5. LiveStreamSession frame generation, FPS & Sampling rate pacing, and realtime metrics.
6. Test-UI FastAPI live endpoints (/api/live/*).
"""

import importlib
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from starlette.testclient import TestClient

from app.constants import (
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
    VIOLATION_RESTRICTED_AREA,
    STATE_COMPLIANT,
    STATE_CANDIDATE,
)
from app.detection.adapter import Detection
from app.association.associator import PersonPPE
from app.video.video_reader import (
    is_youtube_url,
    resolve_youtube_url,
    VideoSourceError,
    VideoReader,
)
from app.rules.safety import is_inside_roi, evaluate as evaluate_safety
from app.video.visualizer import draw_roi_polygons, draw_detections
from app.live_engine import LiveStreamSession, LiveEngineManager, live_engine_manager

test_ui_server = importlib.import_module("test-ui.server")
app = test_ui_server.app


# ==============================================================================
# 1. YouTube URL Whitelist & Resolution Tests
# ==============================================================================

def test_is_youtube_url_whitelist():
    """Verify is_youtube_url only recognizes valid and safe YouTube domains."""
    valid_urls = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=xyz123",
        "https://m.youtube.com/watch?v=abc",
        "https://youtu.be/dQw4w9WgXcQ",
        "http://www.youtube.com/live/stream1",
    ]
    for url in valid_urls:
        assert is_youtube_url(url) is True, f"Failed to identify valid YouTube URL: {url}"

    invalid_urls = [
        "https://evil.com/video.mp4",
        "http://youtube.com.attacker.com/watch",
        "rtsp://192.168.1.100:554/live",
        "http://localhost:8000/sample.mp4",
        "not_a_url",
        123,
        None,
    ]
    for url in invalid_urls:
        assert is_youtube_url(url) is False, f"Erroneously matched invalid YouTube URL: {url}"


def test_resolve_youtube_url_security_rejection():
    """Verify resolve_youtube_url rejects untrusted or malicious non-YouTube URLs."""
    with pytest.raises(VideoSourceError, match="không an toàn"):
        resolve_youtube_url("https://malicious-site.com/video.mp4")


def test_resolve_youtube_url_success():
    """Verify resolve_youtube_url invokes yt-dlp correctly and returns stream URL."""
    fake_stream_url = "https://rr3---sn-4g5ednks.googlevideo.com/videoplayback?id=123"
    with patch("yt_dlp.YoutubeDL") as mock_ydl_cls:
        mock_ydl = MagicMock()
        mock_ydl.extract_info.return_value = {"url": fake_stream_url}
        mock_ydl_cls.return_value.__enter__.return_value = mock_ydl

        res = resolve_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert res == fake_stream_url
        mock_ydl.extract_info.assert_called_once_with("https://www.youtube.com/watch?v=dQw4w9WgXcQ", download=False)


# ==============================================================================
# 2. Foot-point Polygon ROI Checking (D08.pdf Section 2.6 & Example 5)
# ==============================================================================

def test_is_inside_roi_foot_point():
    """Verify is_inside_roi checks bottom-center (foot point) against polygon ROI."""
    # Polygon 200x200 square at (100, 100) -> (300, 300)
    poly = [(100, 100), (300, 100), (300, 300), (100, 300)]

    # Person 1: foot at (200, 250) -> inside
    p1_bbox = (150, 100, 250, 250)
    assert is_inside_roi(p1_bbox, poly) is True

    # Person 2: foot at (200, 350) -> outside below polygon
    p2_bbox = (150, 100, 250, 350)
    assert is_inside_roi(p2_bbox, poly) is False

    # Person 3: foot at (50, 200) -> outside to the left
    p3_bbox = (0, 100, 100, 200)
    assert is_inside_roi(p3_bbox, poly) is False

    # Dict format: {"points": [...]}
    assert is_inside_roi(p1_bbox, {"points": poly}) is True

    # Empty / None ROI returns False
    assert is_inside_roi(p1_bbox, None) is False
    assert is_inside_roi(p1_bbox, []) is False


# ==============================================================================
# 3. Safety Rule Engine Restricted Area Integration
# ==============================================================================

def test_safety_rules_with_restricted_area():
    """Verify evaluate_safety flags RESTRICTED_AREA violation when person steps into ROI."""
    poly = [(100, 100), (300, 100), (300, 300), (100, 300)]

    # Person with compliant PPE (has helmet + vest)
    p_inside = Detection(class_name="person", confidence=0.95, bbox=(150, 100, 250, 250), track_id=1)
    hm = Detection(class_name="helmet", confidence=0.90, bbox=(160, 100, 240, 140), track_id=2)
    vt = Detection(class_name="safety_vest", confidence=0.90, bbox=(160, 150, 240, 240), track_id=3)
    asso_inside = [PersonPPE(1, p_inside.bbox, helmet_track_id=2, vest_track_id=3)]

    # 1. Inside ROI with restricted area enabled -> VIOLATION_CANDIDATE with RESTRICTED_AREA
    states = evaluate_safety(
        detections=[p_inside, hm, vt],
        associations=asso_inside,
        frame_w=1000,
        frame_h=1000,
        roi_polygons=[poly],
        enable_restricted_area=True,
    )
    assert len(states) == 1
    assert states[0].status == STATE_CANDIDATE
    assert VIOLATION_RESTRICTED_AREA in states[0].violations

    # 2. Outside ROI -> COMPLIANT
    p_outside = Detection(class_name="person", confidence=0.95, bbox=(400, 100, 500, 250), track_id=4)
    hm_out = Detection(class_name="helmet", confidence=0.90, bbox=(410, 100, 490, 140), track_id=5)
    vt_out = Detection(class_name="safety_vest", confidence=0.90, bbox=(410, 150, 490, 240), track_id=6)
    asso_outside = [PersonPPE(4, p_outside.bbox, helmet_track_id=5, vest_track_id=6)]

    states_out = evaluate_safety(
        detections=[p_outside, hm_out, vt_out],
        associations=asso_outside,
        frame_w=1000,
        frame_h=1000,
        roi_polygons=[poly],
        enable_restricted_area=True,
    )
    assert states_out[0].status == STATE_COMPLIANT
    assert len(states_out[0].violations) == 0

    # 3. Inside ROI but enable_restricted_area=False -> COMPLIANT
    states_disabled = evaluate_safety(
        detections=[p_inside, hm, vt],
        associations=asso_inside,
        frame_w=1000,
        frame_h=1000,
        roi_polygons=[poly],
        enable_restricted_area=False,
    )
    assert states_disabled[0].status == STATE_COMPLIANT


# ==============================================================================
# 4. Visualizer Rendering Tests
# ==============================================================================

def test_visualizer_roi_and_restricted_violation():
    """Verify visualizer renders ROI polygons and restricted area violations properly."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    poly = [(50, 50), (250, 50), (250, 250), (50, 250)]

    # Draw ROI
    out_frame = draw_roi_polygons(frame, [poly])
    assert out_frame.shape == (480, 640, 3)

    # Draw detections with Restricted Area violation
    p_det = Detection(class_name="person", confidence=0.9, bbox=(60, 60, 200, 240), track_id=1)
    fake_state = MagicMock(person_track_id=1, violations=[VIOLATION_RESTRICTED_AREA])
    drawn = draw_detections(out_frame, [p_det], person_states=[fake_state], roi_polygons=[poly])
    assert drawn.shape == (480, 640, 3)


# ==============================================================================
# 5. LiveStreamSession & Realtime Metrics Tests
# ==============================================================================

def test_live_stream_session_config_and_metrics():
    """Verify LiveStreamSession hot-updating and realtime metric tracking."""
    session = LiveStreamSession(
        camera_id="CAM-TEST",
        source=0,
        target_fps=30.0,
        ai_fps=10.0,
        roi_polygons=[[(0, 0), (100, 0), (100, 100), (0, 100)]],
    )
    assert session.target_fps == 30.0
    assert session.ai_fps == 10.0
    assert session.metrics["target_fps"] == 30.0

    # Test hot-update config
    session.update_config(target_fps=20.0, ai_fps=10.0, enable_no_helmet=False)
    assert session.target_fps == 20.0
    assert session.ai_fps == 10.0
    assert session.enable_no_helmet is False
    assert session.metrics["target_fps"] == 20.0


def test_live_stream_session_frame_loop_mock():
    """Verify LiveStreamSession frame loop produces MJPEG bytes and updates metrics."""
    fake_frame = np.zeros((240, 320, 3), dtype=np.uint8)

    with patch("app.live_engine.VideoReader") as mock_vr_cls, \
         patch("app.live_engine.Detector") as mock_det_cls:

        # Mock VideoReader returning 3 frames then stopping
        mock_vr = MagicMock()
        mock_vr.is_stream = True
        mock_vr.fps = 25.0
        mock_vr.__enter__.return_value = mock_vr
        mock_vr.__iter__.return_value = [(1, fake_frame), (2, fake_frame), (3, fake_frame)]
        mock_vr_cls.return_value = mock_vr

        # Mock Detector
        mock_det = MagicMock()
        mock_det.load.return_value = mock_det
        mock_det.detect.return_value = []
        mock_det_cls.return_value = mock_det

        session = LiveStreamSession(
            camera_id="CAM-MOCK",
            source="mock_stream",
            target_fps=25.0,
            ai_fps=25.0,
        )
        session.start()
        # Wait briefly for thread to complete the 3 frames
        session._thread.join(timeout=2.0)

        assert session.frame_number == 3
        assert session.latest_jpeg_bytes is not None
        assert session.status == "stopped"

        # Check MJPEG generator produces at least one frame block
        gen = session.generate_mjpeg()
        # Because session is stopped, generator should terminate cleanly
        items = list(gen)
        # Should finish cleanly
        session.stop()


# ==============================================================================
# 6. Test-UI FastAPI Live Endpoints Tests
# ==============================================================================

def test_api_live_endpoints_flow():
    """Verify FastAPI /api/live endpoints for starting, configuring, querying, and stopping live streams."""
    client = TestClient(app)

    with patch("app.live_engine.VideoReader"), patch("app.live_engine.Detector"):
        # 1. Start live stream
        start_payload = {
            "camera_id": "CAM-E2E-TEST",
            "source": "0",
            "target_fps": 25.0,
            "ai_fps": 15.0,
            "roi_polygons": [[(10, 10), (100, 10), (100, 100), (10, 100)]],
            "enable_no_helmet": True,
            "enable_no_vest": True,
            "enable_restricted_area": True,
            "confirmation_duration_s": 2.5,
            "confirmation_duration_vest_s": 4.5,
            "confirmation_duration_restricted_s": 1.5,
            "cooldown_s": 45.0,
            "confidence_threshold": 0.72,
        }
        res = client.post("/api/live/start", json=start_payload)
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "started"
        assert data["camera_id"] == "CAM-E2E-TEST"

        # 2. Query stats (includes active_config)
        res_stats = client.get("/api/live/CAM-E2E-TEST/stats")
        assert res_stats.status_code == 200
        stats_data = res_stats.json()
        assert stats_data["camera_id"] == "CAM-E2E-TEST"
        assert "metrics" in stats_data
        assert stats_data["metrics"]["target_fps"] == 25.0
        assert stats_data["metrics"]["ai_fps"] == 15.0
        assert "active_config" in stats_data
        ac = stats_data["active_config"]
        assert ac["target_fps"] == 25.0
        assert ac["ai_fps"] == 15.0
        assert ac["confirmation_duration_s"] == 2.5
        assert ac["confirmation_duration_vest_s"] == 4.5
        assert ac["confirmation_duration_restricted_s"] == 1.5
        assert ac["cooldown_s"] == 45.0
        assert ac["confidence_threshold"] == 0.72
        assert ac["enable_no_helmet"] is True
        assert ac["enable_no_vest"] is True
        assert ac["enable_restricted_area"] is True
        assert ac["enable_scene_cut"] is True
        assert ac["model_path"]

        # 3. Hot-update config & verify /stats active_config reflects update
        patch_payload = {
            "target_fps": 20.0,
            "ai_fps": 10.0,
            "cooldown_s": 18.0,
            "confidence_threshold": 0.65,
            "confirmation_duration_s": 1.5,
            "confirmation_duration_vest_s": 3.5,
            "confirmation_duration_restricted_s": 6.0,
        }
        res_patch = client.patch("/api/live/CAM-E2E-TEST/config", json=patch_payload)
        assert res_patch.status_code == 200
        patch_data = res_patch.json()
        assert patch_data["target_fps"] == 20.0
        assert patch_data["ai_fps"] == 10.0

        res_stats_after = client.get("/api/live/CAM-E2E-TEST/stats")
        assert res_stats_after.status_code == 200
        ac_after = res_stats_after.json()["active_config"]
        assert ac_after["target_fps"] == 20.0
        assert ac_after["ai_fps"] == 10.0
        assert ac_after["cooldown_s"] == 18.0
        assert ac_after["confidence_threshold"] == 0.65
        assert ac_after["confirmation_duration_s"] == 1.5
        assert ac_after["confirmation_duration_vest_s"] == 3.5
        assert ac_after["confirmation_duration_restricted_s"] == 6.0

        # 4. List active sessions
        res_list = client.get("/api/live/sessions")
        assert res_list.status_code == 200
        sessions = res_list.json()
        assert any(s["camera_id"] == "CAM-E2E-TEST" for s in sessions)

        # 5. Stop session
        res_stop = client.post("/api/live/CAM-E2E-TEST/stop")
        assert res_stop.status_code == 200
        assert res_stop.json()["status"] == "stopped"

        # 6. Stop already stopped session returns 404
        res_stop_404 = client.post("/api/live/CAM-E2E-TEST/stop")
        assert res_stop_404.status_code == 404


def test_live_before_after_evidence_urls_and_endpoint(tmp_path, monkeypatch):
    """Verify live violations record both snapshot_url and reference_snapshot_url and serve via /api/live/evidence."""
    from app import config
    monkeypatch.setattr(config, "EVIDENCE_DIR", str(tmp_path))

    session = LiveStreamSession(camera_id="CAM-EV", source=0, dispatch_enabled=False)
    frame_viol = np.full((120, 160, 3), 50, dtype=np.uint8)
    frame_ref = np.full((120, 160, 3), 120, dtype=np.uint8)
    p_det = Detection(class_name="person", confidence=0.9, bbox=(20, 20, 100, 110), track_id=7)

    ev = MagicMock(
        event_id="a1b2c3d4e5f6",
        camera_id="CAM-EV",
        person_track_id=7,
        canonical_person_id=7,
        violation_type=VIOLATION_NO_VEST,
        start_t=1.0,
        confirmed_t=3.0,
        duration_s=2.0,
        reference_frame=frame_ref,
        reference_bbox=(20, 20, 100, 110),
        reference_type="COMPLIANT",
    )

    session._dispatch_evidence_async(frame_viol, [p_det], ev, 160, 120, frame_num=75)
    assert len(session.recent_violations) == 1
    rec = session.recent_violations[0]
    assert rec["snapshot_url"] == "/api/live/evidence/a1b2c3d4e5f6.jpg"
    assert rec["reference_snapshot_url"] == "/api/live/evidence/a1b2c3d4e5f6_ref.jpg"
    assert rec["has_reference"] is True
    assert rec["frame"] == 75

    client = TestClient(app)
    res_viol = client.get("/api/live/evidence/a1b2c3d4e5f6.jpg")
    assert res_viol.status_code == 200
    assert res_viol.headers["content-type"] == "image/jpeg"

    res_ref = client.get("/api/live/evidence/a1b2c3d4e5f6_ref.jpg")
    assert res_ref.status_code == 200
    assert res_ref.headers["content-type"] == "image/jpeg"

    res_bad = client.get("/api/live/evidence/evil_name.jpg")
    assert res_bad.status_code == 400


def test_live_stream_vest_confirmation_duration_4s():
    """Verify live stream strictly enforces 4.0s for vest violations and does not override it to 2.0s in AI loop."""
    from app.rules.confirmation import ViolationConfirmation
    from app.rules.deduplication import ViolationDeduplicator
    from unittest.mock import MagicMock

    session = LiveStreamSession(
        camera_id="CAM-VEST-TEST",
        source=0,
        confirmation_duration_s=2.0,
        confirmation_duration_vest_s=4.0,
        dispatch_enabled=False,
    )
    assert session.confirmation_duration_s == 2.0
    assert session.confirmation_duration_vest_s == 4.0

    confirmation = ViolationConfirmation(
        duration_s=session.confirmation_duration_s,
        duration_map={
            VIOLATION_NO_HELMET: session.confirmation_duration_s,
            VIOLATION_NO_VEST: session.confirmation_duration_vest_s,
            VIOLATION_RESTRICTED_AREA: session.confirmation_duration_restricted_s,
        },
    )
    dedup = ViolationDeduplicator(camera_id="CAM-VEST-TEST", cooldown_s=30.0)

    # Mock detector that returns person #11 wearing helmet but no safety vest
    mock_detector = MagicMock()
    p_det = Detection(class_name="person", confidence=0.95, bbox=(50, 50, 200, 300), track_id=11)
    h_det = Detection(class_name="helmet", confidence=0.92, bbox=(90, 50, 150, 90), track_id=None)
    mock_detector.detect.return_value = [p_det, h_det]

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    ai_fps_window = []

    # t=0.0s: Start observing person 11 without vest
    session._process_ai_step(1, dummy_frame, 0.0, mock_detector, confirmation, dedup, ai_fps_window)
    assert len(session.recent_violations) == 0
    # Ensure line 609 kept vest duration at 4.0s
    assert confirmation.get_duration(VIOLATION_NO_VEST) == 4.0

    # t=2.0s: Should NOT confirm NO_VEST yet (needs 4.0s)
    session._process_ai_step(20, dummy_frame, 2.0, mock_detector, confirmation, dedup, ai_fps_window)
    assert len(session.recent_violations) == 0
    assert confirmation.get_duration(VIOLATION_NO_VEST) == 4.0

    # t=3.5s: Still should NOT confirm
    session._process_ai_step(35, dummy_frame, 3.5, mock_detector, confirmation, dedup, ai_fps_window)
    assert len(session.recent_violations) == 0

    # t=4.1s: Has exceeded 4.0s -> Now confirmed!
    session._process_ai_step(41, dummy_frame, 4.1, mock_detector, confirmation, dedup, ai_fps_window)
    # Wait for async background evidence dispatch thread
    import time
    for _ in range(20):
        if len(session.recent_violations) > 0:
            break
        time.sleep(0.05)
    assert len(session.recent_violations) == 1
    rec = session.recent_violations[0]
    assert rec["person_id"] == 11
    assert rec["violation_type"] == VIOLATION_NO_VEST
    assert rec["duration_s"] >= 4.0


def test_dynamic_cooldown_duration_ms_in_build_violation_event_and_live_dispatch(tmp_path, monkeypatch):
    """Verify _build_violation_event and LiveStreamSession dispatch use dynamic session/pipeline cooldown_s."""
    from app import config
    from app.main import _build_violation_event

    monkeypatch.setattr(config, "EVIDENCE_DIR", str(tmp_path))

    p_det = Detection(class_name="person", confidence=0.94, bbox=(20, 20, 120, 220), track_id=5)
    ev = MagicMock(
        event_id="b1c2d3e4f5a6",
        camera_id="CAM-COOLDOWN",
        person_track_id=5,
        canonical_person_id=5,
        violation_type=VIOLATION_NO_HELMET,
        start_t=1.0,
        confirmed_t=3.0,
        duration_s=2.0,
        reference_frame=None,
        reference_bbox=None,
        reference_type="COMPLIANT",
    )

    # 1. Explicit cooldown_s overrides static config.COOLDOWN_DURATION_S
    built_custom = _build_violation_event(
        ev=ev,
        frame_w=640,
        frame_h=480,
        snapshot_url="http://localhost:8893/evidences/SITE-01/CAM-COOLDOWN/b1c2d3e4f5a6.jpg",
        all_detections=[p_det],
        model_name="yolo11s.pt",
        cooldown_s=12.5,
    )
    assert built_custom.metadata.cooldownDurationMs == 12500

    # 2. Default fallback when cooldown_s is None matches config.COOLDOWN_DURATION_S * 1000
    built_default = _build_violation_event(
        ev=ev,
        frame_w=640,
        frame_h=480,
        snapshot_url="http://localhost:8893/evidences/SITE-01/CAM-COOLDOWN/b1c2d3e4f5a6.jpg",
        all_detections=[p_det],
        model_name="yolo11s.pt",
    )
    assert built_default.metadata.cooldownDurationMs == int(config.COOLDOWN_DURATION_S * 1000)

    # 3. LiveStreamSession dispatches ViolationEvent with its active/hot-updated cooldown_s
    session = LiveStreamSession(
        camera_id="CAM-COOLDOWN",
        source=0,
        cooldown_s=45.0,
        dispatch_enabled=True,
    )
    session.update_config(cooldown_s=15.0)

    captured_events = []
    frame_viol = np.full((120, 160, 3), 60, dtype=np.uint8)
    with patch("app.storage.minio_client.upload_snapshot", side_effect=RuntimeError("offline")), \
         patch("app.live_engine.dispatch_event", side_effect=lambda evt, sync=True: captured_events.append(evt) or "http"):
        session._dispatch_evidence_async(frame_viol, [p_det], ev, 160, 120, frame_num=10)

    assert len(captured_events) == 1
    assert captured_events[0].metadata.cooldownDurationMs == 15000

    # 4. Non-finite cooldown_s falls back safely to config.COOLDOWN_DURATION_S * 1000
    built_nan = _build_violation_event(
        ev=ev,
        frame_w=640,
        frame_h=480,
        snapshot_url="http://localhost:8893/evidences/SITE-01/CAM-COOLDOWN/b1c2d3e4f5a6.jpg",
        all_detections=[p_det],
        model_name="yolo11s.pt",
        cooldown_s=float("nan"),
    )
    assert built_nan.metadata.cooldownDurationMs == int(config.COOLDOWN_DURATION_S * 1000)

    # 5. LiveStreamSession.__init__ defaults cooldown_s to config.COOLDOWN_DURATION_S & clamps confidence
    monkeypatch.setattr(config, "COOLDOWN_DURATION_S", 75)
    sess_default = LiveStreamSession(camera_id="CAM-DEF", source=0, confidence_threshold=2.0)
    assert sess_default.cooldown_s == 75.0
    assert sess_default.confidence_threshold == 1.0


def test_run_pipeline_emits_dynamic_cooldown_duration_ms(tmp_path, monkeypatch):
    """Verify run_pipeline() passes SafetyRulesConfig.cooldown_s into ViolationEvent.metadata.cooldownDurationMs."""
    from app import config
    from app import main as main_mod
    from app.clients.backend_client import SafetyRulesConfig
    from app.rules.deduplication import ViolationEvent as DedupEvent

    monkeypatch.setattr(config, "EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "SAVE_OUTPUT_VIDEO", False)
    monkeypatch.setattr(main_mod, "_shutdown_requested", False)

    fake_frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    p_det = Detection(class_name="person", confidence=0.95, bbox=(20, 20, 100, 110), track_id=3)
    dedup_ev = DedupEvent(
        event_id="c1d2e3f4a5b6",
        camera_id="CAM-PIPE",
        person_track_id=3,
        canonical_person_id=3,
        violation_type=VIOLATION_NO_HELMET,
        start_t=0.0,
        confirmed_t=2.0,
        duration_s=2.0,
    )

    fake_reader = MagicMock()
    fake_reader.is_stream = False
    fake_reader.fps = 25.0
    fake_reader.size = (160, 120)
    fake_reader.__enter__.return_value = fake_reader
    fake_reader.__iter__.return_value = [(1, fake_frame)]

    fake_detector = MagicMock()
    fake_detector.model_path = "yolo11s.pt"
    fake_detector.device = "cpu"
    fake_detector.conf = 0.77
    fake_detector.load.return_value = fake_detector
    fake_detector.detect.return_value = [p_det]

    dispatched_events = []
    fake_rules = SafetyRulesConfig(
        confidence=0.77,
        helmet_confirmation_s=2.0,
        vest_confirmation_s=4.0,
        cooldown_s=77,
    )

    with patch("app.main.VideoReader", return_value=fake_reader), \
         patch("app.main.Detector", return_value=fake_detector), \
         patch("app.main.ViolationConfirmation") as mock_conf_cls, \
         patch("app.main.ViolationDeduplicator") as mock_dedup_cls, \
         patch("app.main.save_evidence") as mock_save_ev, \
         patch("app.main.dispatch_event", side_effect=lambda evt: dispatched_events.append(evt) or "http"), \
         patch("app.main.flush_offline_buffer", return_value=0), \
         patch("app.main.flush_producer"):
        mock_conf_cls.return_value.update.return_value = []
        mock_dedup_cls.return_value.filter.return_value = [dedup_ev]
        mock_save_ev.return_value = MagicMock(
            status="saved",
            path=str(tmp_path / "c1d2e3f4a5b6.jpg"),
            reference_path="",
        )

        rc = main_mod.run_pipeline(
            source="demo.mp4",
            camera_id="CAM-PIPE",
            out_dir=str(tmp_path),
            rules=fake_rules,
        )

    assert rc == 0
    assert len(dispatched_events) == 1
    assert dispatched_events[0].metadata.cooldownDurationMs == 77000


def test_scan_models_from_disk_defaults_to_yolo11s_joint_phase3(tmp_path, monkeypatch):
    """Default model from GET /api/models must follow config.YOLO_MODEL_PATH / yolo11s_joint_phase3.pt, never hardcoded yolo11m."""
    from app import config
    from app.live_api import scan_models_from_disk

    for fname in ("yolo11m-best.pt", "yolo11s_joint_phase3.pt"):
        f = tmp_path / fname
        f.write_bytes(b"\x00" * 2048)

    monkeypatch.setattr(config, "YOLO_MODEL_PATH", "models/yolo11s_joint_phase3.pt")
    models = scan_models_from_disk(tmp_path)
    by_name = {m["name"]: m for m in models}
    assert by_name["yolo11s_joint_phase3"]["is_default"] is True
    assert by_name["yolo11m-best"]["is_default"] is False
    assert models[0]["name"] == "yolo11s_joint_phase3"

    # When configured YOLO_MODEL_PATH does not exist on disk, fallback to yolo11s_joint_phase3.pt
    monkeypatch.setattr(config, "YOLO_MODEL_PATH", "models/nonexistent.pt")
    models_fb = scan_models_from_disk(tmp_path)
    assert models_fb[0]["name"] == "yolo11s_joint_phase3"
    assert models_fb[0]["is_default"] is True


def test_raw_evidence_endpoint_and_schema(tmp_path, monkeypatch):
    """GET /api/live/evidence/<12hex>_raw.jpg must pass validation and Evidence hides null raw fields."""
    from app import config
    from app.live_api import EVIDENCE_FILE_RE
    from app.schemas.violation_event import Evidence

    assert EVIDENCE_FILE_RE.match("a1b2c3d4e5f6.jpg")
    assert EVIDENCE_FILE_RE.match("a1b2c3d4e5f6_ref.jpg")
    assert EVIDENCE_FILE_RE.match("a1b2c3d4e5f6_raw.jpg")
    assert not EVIDENCE_FILE_RE.match("a1b2c3d4e5f6_evil.jpg")

    monkeypatch.setattr(config, "EVIDENCE_DIR", str(tmp_path))
    raw_file = tmp_path / "a1b2c3d4e5f6_raw.jpg"
    raw_file.write_bytes(b"\xff\xd8\xff\xe0RAW")

    client = TestClient(app)
    res = client.get("/api/live/evidence/a1b2c3d4e5f6_raw.jpg")
    assert res.status_code == 200
    assert res.content == b"\xff\xd8\xff\xe0RAW"

    ev_without_raw = Evidence(snapshotUrl="https://cdn.example.com/a.jpg").model_dump()
    assert "rawSnapshotUrl" not in ev_without_raw
    assert "rawObjectKey" not in ev_without_raw
    assert "rawChecksum" not in ev_without_raw

    ev_with_raw = Evidence(
        snapshotUrl="https://cdn.example.com/a.jpg",
        rawSnapshotUrl="https://cdn.example.com/a_raw.jpg",
        rawObjectKey="evidences/s/c/a_raw.jpg",
        rawChecksum="abc123",
    ).model_dump()
    assert ev_with_raw["rawSnapshotUrl"] == "https://cdn.example.com/a_raw.jpg"
    assert ev_with_raw["rawObjectKey"] == "evidences/s/c/a_raw.jpg"
    assert ev_with_raw["rawChecksum"] == "abc123"


def test_live_dispatch_uploads_clean_raw_frame(tmp_path, monkeypatch):
    """_dispatch_evidence_async must save clean raw frame, upload with _raw suffix, and populate payload."""
    import numpy as np
    from unittest.mock import patch
    from app import config
    from app.detection.adapter import Detection
    from app.live_engine import LiveStreamSession
    from app.rules.deduplication import ViolationEvent as DedupEvent
    from app.constants import VIOLATION_NO_HELMET

    monkeypatch.setattr(config, "EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "KAFKA_ENABLED", False)

    sess = LiveStreamSession(
        camera_id="CAM-RAW",
        source="demo.mp4",
        site_id="SITE-RAW",
        dispatch_enabled=True,
    )
    frame_clean = np.zeros((48, 64, 3), dtype=np.uint8)
    det = Detection(class_name="person", confidence=0.9, bbox=(10, 10, 50, 40), track_id=1)
    ev = DedupEvent(
        event_id="abcdef123456",
        camera_id="CAM-RAW",
        person_track_id=1,
        canonical_person_id=1,
        violation_type=VIOLATION_NO_HELMET,
        start_t=0.0,
        confirmed_t=2.0,
        duration_s=2.0,
    )

    uploaded_suffixes = []
    dispatched = []

    def fake_upload(image_bytes, site_code, camera_code, track_id, suffix=""):
        uploaded_suffixes.append(suffix)
        return f"http://minio.local:9000/ppe-evidences/evidences/{site_code}/{camera_code}/{suffix}.jpg"

    with patch("app.storage.minio_client.upload_snapshot", side_effect=fake_upload), \
         patch("app.live_engine.dispatch_event", side_effect=lambda evt, sync=False: dispatched.append(evt) or "http"):
        sess._dispatch_evidence_async(
            frame_copy=frame_clean,
            detections_copy=[det],
            ev=ev,
            frame_w=64,
            frame_h=48,
            person_states_copy=[],
            frame_num=1,
            cooldown_s=30.0,
        )

    assert "abcdef123456" in uploaded_suffixes
    assert "abcdef123456_raw" in uploaded_suffixes
    assert len(dispatched) == 1
    assert dispatched[0].evidence.rawSnapshotUrl.endswith("abcdef123456_raw.jpg")
    assert dispatched[0].evidence.rawChecksum is not None
    assert sess.recent_violations[-1]["raw_snapshot_url"] == "/api/live/evidence/abcdef123456_raw.jpg"

