from app.clients.backend_client import _parse_safety_rules_payload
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


def test_normalize_and_merge_site_restricted_areas():
    # Zero-area placeholder must be rejected
    assert _is_valid_polygon([{"x": 0, "y": 0}, {"x": 0, "y": 0}, {"x": 0, "y": 0}]) is False

    site_areas = [
        {
            "id": "active-area",
            "status": "ACTIVE",
            "boundary": [
                {"x": 0.2, "y": 0.2},
                {"x": 0.6, "y": 0.2},
                {"x": 0.6, "y": 0.6},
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
    assert len(normalized) == 1
    assert normalized[0][0]["x"] == 0.2

    cam_cfg = {
        "roiPolygons": [
            {
                "name": "Already Plotted",
                "points": [
                    {"x": 0.2, "y": 0.2},
                    {"x": 0.6, "y": 0.2},
                    {"x": 0.6, "y": 0.6},
                ],
            }
        ]
    }
    merged = _extract_roi_polygons_from_config(cam_cfg, extra_restricted_areas=site_areas)
    assert merged is not None
    # Duplicate polygon must not be added twice, inactive & zero-area filtered out
    assert len(merged) == 1

    # Works even when cam_cfg is None
    only_site = _extract_roi_polygons_from_config(None, extra_restricted_areas=site_areas)
    assert only_site is not None and len(only_site) == 1
