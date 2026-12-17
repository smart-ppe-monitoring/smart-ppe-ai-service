import numpy as np
from unittest.mock import patch

from app.clients.backend_client import _parse_safety_rules_payload
from app.live_engine import LiveStreamSession
from app.live_sync import (
    _extract_roi_polygons_from_config,
    _is_valid_polygon,
    _normalize_polygon_list,
)


def test_parse_safety_rules_payload_extracts_restricted_areas():
    payload = {
        "confidenceThreshold": 0.72,
        "helmetConfirmationDuration": 2.0,
        "vestConfirmationDuration": 4.0,
        "cooldownDuration": 30,
        "rules": {
            "enableNoHelmet": True,
            "enableNoVest": True,
            "enableRestrictedArea": True,
        },
        "restrictedAreas": [
            {
                "id": "area-1",
                "name": "Crane Swing Zone",
                "zoneId": "zone-1",
                "status": "ACTIVE",
                "boundary": [
                    {"x": 0.1, "y": 0.1},
                    {"x": 0.4, "y": 0.1},
                    {"x": 0.4, "y": 0.4},
                ],
            }
        ],
    }

    parsed = _parse_safety_rules_payload(payload)
    assert parsed.enable_restricted_area is True
    assert len(parsed.restricted_areas) == 1
    assert parsed.restricted_areas[0]["id"] == "area-1"


def test_normalize_and_isolate_camera_restricted_areas():
    # Zero-area placeholder must be rejected
    assert _is_valid_polygon([{"x": 0, "y": 0}, {"x": 0, "y": 0}, {"x": 0, "y": 0}]) is False

    site_areas = [
        {
            "id": "active-area-cam-a",
            "status": "ACTIVE",
            "boundary": [
                {"x": 0.2, "y": 0.2},
                {"x": 0.6, "y": 0.2},
                {"x": 0.6, "y": 0.6},
            ],
        },
        {
            "id": "other-camera-area",
            "status": "ACTIVE",
            "boundary": [
                {"x": 0.1, "y": 0.1},
                {"x": 0.3, "y": 0.1},
                {"x": 0.3, "y": 0.3},
            ],
        },
        {
            "id": "inactive-area",
            "status": "INACTIVE",
            "boundary": [
                {"x": 0.7, "y": 0.7},
                {"x": 0.9, "y": 0.7},
                {"x": 0.9, "y": 0.9},
            ],
        },
        {
            "id": "zero-placeholder",
            "status": "ACTIVE",
            "boundary": [{"x": 0, "y": 0}, {"x": 0, "y": 0}, {"x": 0, "y": 0}],
        },
    ]

    normalized = _normalize_polygon_list(site_areas)
    assert len(normalized) == 2

    cam_cfg = {
        "roiPolygons": [
            {
                "restrictedAreaId": "active-area-cam-a",
                "name": "Already Plotted",
                "points": [
                    {"x": 0.2, "y": 0.2},
                    {"x": 0.6, "y": 0.2},
                    {"x": 0.6, "y": 0.6},
                ],
            },
            {
                "restrictedAreaId": "inactive-area",
                "name": "Disabled Area",
                "points": [
                    {"x": 0.7, "y": 0.7},
                    {"x": 0.9, "y": 0.7},
                    {"x": 0.9, "y": 0.9},
                ],
            },
        ]
    }
    # Default include_site_fallback=False: does NOT leak other-camera-area into Cam A,
    # while excluding inactive-area via site status
    isolated = _extract_roi_polygons_from_config(cam_cfg, extra_restricted_areas=site_areas)
    assert isolated is not None
    assert len(isolated) == 1
    assert isolated[0][0]["x"] == 0.2

    # Unplotted camera (cfg=None or empty) must NOT inherit another camera's polygons by default
    assert _extract_roi_polygons_from_config(None, extra_restricted_areas=site_areas) is None
    assert _extract_roi_polygons_from_config({}, extra_restricted_areas=site_areas) is None

    # Explicit opt-in include_site_fallback=True remains available if explicitly requested
    with_fallback = _extract_roi_polygons_from_config(
        None, extra_restricted_areas=site_areas, include_site_fallback=True
    )
    assert with_fallback is not None and len(with_fallback) == 2


def test_raw_snapshot_and_roi_toggle_in_publish():
    sess = LiveStreamSession(
        camera_id="CAM-ROI-TEST",
        source="0",
        roi_polygons=[[{"x": 0.2, "y": 0.2}, {"x": 0.8, "y": 0.2}, {"x": 0.8, "y": 0.8}]],
        enable_restricted_area=False,
    )
    assert sess.get_raw_snapshot_jpeg() is None

    raw = np.full((120, 160, 3), 128, dtype=np.uint8)
    sess._latest_raw_frame = raw
    jpeg = sess.get_raw_snapshot_jpeg()
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8"

    assert sess.acquire_viewer() is True
    fps_win: list[float] = []
    with patch("app.live_engine.draw_detections") as mock_draw:
        sess._encode_and_publish_frame(raw, fps_win)
        assert mock_draw.call_count == 1
        assert mock_draw.call_args.kwargs.get("roi_polygons") == []
    sess.release_viewer()
