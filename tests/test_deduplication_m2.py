from types import SimpleNamespace
import numpy as np

from app.constants import VIOLATION_NO_HELMET
from app.detection.adapter import PERSON
from app.live_engine import LiveStreamSession
from app.rules.deduplication import ViolationDeduplicator
from app.server import ProductionLiveStartRequest
from app.video.scene_cut import SceneCutDetector


def test_dedup_allows_two_distinct_workers_within_30s_even_after_enable_call():
    dedup = ViolationDeduplicator(camera_id="CAM-MULTI", cooldown_s=30.0)
    dedup.enable_camera_level_cooldown()

    ev_a = dedup.filter(
        [SimpleNamespace(person_track_id=1, violation_type=VIOLATION_NO_HELMET, start_t=0.0, confirmed_t=2.0, duration_s=2.0)],
        [SimpleNamespace(class_name=PERSON, track_id=1, bbox=(10, 20, 90, 220))],
        t=2.0,
    )
    ev_b = dedup.filter(
        [SimpleNamespace(person_track_id=2, violation_type=VIOLATION_NO_HELMET, start_t=1.0, confirmed_t=3.0, duration_s=2.0)],
        [
            SimpleNamespace(class_name=PERSON, track_id=1, bbox=(10, 20, 90, 220)),
            SimpleNamespace(class_name=PERSON, track_id=2, bbox=(250, 20, 330, 220)),
        ],
        t=3.0,
    )
    assert len(ev_a) == 1
    assert len(ev_b) == 1
    assert ev_a[0].canonical_person_id != ev_b[0].canonical_person_id

    # Worker 1 repeating within <30s is suppressed, then emits after 30s
    ev_a_dup = dedup.filter(
        [SimpleNamespace(person_track_id=1, violation_type=VIOLATION_NO_HELMET, start_t=10.0, confirmed_t=12.0, duration_s=2.0)],
        [SimpleNamespace(class_name=PERSON, track_id=1, bbox=(10, 20, 90, 220))],
        t=12.0,
    )
    assert len(ev_a_dup) == 0

    ev_a_after = dedup.filter(
        [SimpleNamespace(person_track_id=1, violation_type=VIOLATION_NO_HELMET, start_t=31.0, confirmed_t=33.0, duration_s=2.0)],
        [SimpleNamespace(class_name=PERSON, track_id=1, bbox=(10, 20, 90, 220))],
        t=33.0,
    )
    assert len(ev_a_after) == 1


def test_dedup_on_tracker_reset_prevents_track_id_1_cooldown_collision():
    dedup = ViolationDeduplicator(camera_id="CAM-CUT", cooldown_s=30.0)

    ev_before = dedup.filter(
        [SimpleNamespace(person_track_id=1, violation_type=VIOLATION_NO_HELMET, start_t=0.0, confirmed_t=2.0, duration_s=2.0)],
        [SimpleNamespace(class_name=PERSON, track_id=1, bbox=(20, 20, 100, 220))],
        t=2.0,
    )
    assert len(ev_before) == 1
    can_before = ev_before[0].canonical_person_id

    # Tracker reset (scene cut / EOF / reconnect): ByteTrack will assign track_id=1 to a new person
    dedup.on_tracker_reset()
    ev_after = dedup.filter(
        [SimpleNamespace(person_track_id=1, violation_type=VIOLATION_NO_HELMET, start_t=3.0, confirmed_t=5.0, duration_s=2.0)],
        [SimpleNamespace(class_name=PERSON, track_id=1, bbox=(300, 20, 380, 220))],
        t=5.0,
    )
    assert len(ev_after) == 1, "New track_id=1 after tracker reset must NOT inherit pre-reset cooldown"
    assert ev_after[0].canonical_person_id > can_before


def test_scene_cut_detector_debounces_rapid_cuts():
    detector = SceneCutDetector(threshold=35.0, cooldown_frames=5)
    black = np.zeros((90, 160, 3), dtype=np.uint8)
    white = np.full((90, 160, 3), 255, dtype=np.uint8)

    assert detector.check(black) is False
    assert detector.check(white) is True
    # Alternating every frame within cooldown_frames=5 must NOT refire continuously
    assert detector.check(black) is False
    assert detector.check(white) is False
    assert detector.check(black) is False
    assert detector.check(white) is False
    # 5th frame since cut (black) reaches cooldown -> cut triggers cleanly
    assert detector.check(black) is True


def test_stabilize_person_tracks_checks_aspect_ratio_and_production_disables_scene_cut():
    req = ProductionLiveStartRequest(camera_id="CAM-01", source="rtsp://192.168.1.50/stream")
    assert req.enable_scene_cut is False

    sess = LiveStreamSession(camera_id="CAM-STAB", source="sample.mp4", dispatch_enabled=False)
    det1 = SimpleNamespace(class_name=PERSON, track_id=1, bbox=(100, 100, 150, 300))  # 50x200 (ar=0.25)
    sess._stabilize_person_tracks([det1], t_s=1.0)
    assert det1.track_id == 1

    # Different person near center with wildly different aspect ratio (150x200, ar=0.75, diff=0.50 >= 0.20)
    det2 = SimpleNamespace(class_name=PERSON, track_id=2, bbox=(50, 100, 200, 300))
    sess._stabilize_person_tracks([det2], t_s=1.5)
    assert det2.track_id == 2, "Must not collapse tracks when bounding box aspect ratio differs >= 0.20"
