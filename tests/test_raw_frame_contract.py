"""Contract tests for clean raw_frame evidence fields."""
from app.schemas.violation_event import (
    BoundingBox,
    Detection,
    Evidence,
    FrameResolution,
    ViolationEvent,
    ViolationItem,
)


def test_evidence_omits_optional_raw_fields_when_none():
    ev = Evidence(snapshotUrl="http://localhost:9000/ppe-evidences/snap.jpg")
    data = ev.model_dump()
    assert data["snapshotUrl"] == "http://localhost:9000/ppe-evidences/snap.jpg"
    for key in ("rawSnapshotUrl", "rawObjectKey", "rawChecksum", "rawFileSize"):
        assert key not in data


def test_violation_event_serializes_raw_frame_fields_when_present():
    event = ViolationEvent(
        cameraCode="CAM-01",
        timestamp="2026-12-31T09:00:00.000Z",
        evidence=Evidence(
            snapshotUrl="http://localhost:9000/ppe-evidences/s/c/snap.jpg",
            rawSnapshotUrl="http://localhost:9000/ppe-evidences/s/c/raw.jpg",
            rawObjectKey="evidences/s/c/raw.jpg",
            rawChecksum="a" * 64,
            rawFileSize=12345,
            frameResolution=FrameResolution(width=1280, height=720),
        ),
        detections=[
            Detection(
                **{
                    "class": "PERSON",
                    "confidence": 0.92,
                    "box": BoundingBox(x=10, y=20, width=100, height=200),
                    "trackId": 7,
                }
            )
        ],
        violations=[
            ViolationItem(violationType="NO_HELMET", severity="HIGH", confidence=0.92)
        ],
    )
    payload = event.model_dump(by_alias=True)
    evidence = payload["evidence"]
    assert evidence["rawSnapshotUrl"].endswith("/raw.jpg")
    assert evidence["rawObjectKey"] == "evidences/s/c/raw.jpg"
    assert evidence["rawChecksum"] == "a" * 64
    assert evidence["rawFileSize"] == 12345
