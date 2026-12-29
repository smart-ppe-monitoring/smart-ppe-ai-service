"""Kiểm thử GĐ 3 — AI Strategy Engine, Dynamic Catalog, Body-Region Associator & Schedules."""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pytest

from app.association.associator import (
    BodyRegionSpec,
    PersonPPE,
    associate,
    build_body_region_spec,
)
from app.constants import (
    PRESENCE_MODE_ABSENCE,
    PRESENCE_MODE_PRESENCE,
    RULE_CATEGORY_BEHAVIOR,
    RULE_CATEGORY_HAZARD,
    RULE_CATEGORY_PPE,
    RULE_CATEGORY_ZONE,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    STRATEGY_POLYGON_ROI,
    STRATEGY_POSE_BEHAVIOR,
    STRATEGY_PPE_BODY_REGION,
    STRATEGY_STANDALONE_EVENT,
    VIOLATION_FALL_DETECTED,
    VIOLATION_FIRE_SMOKE,
    VIOLATION_NO_BOOTS,
    VIOLATION_NO_GLOVES,
    VIOLATION_NO_GOGGLES,
    VIOLATION_NO_HARNESS,
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
    VIOLATION_PEOPLE_COUNT_LIMIT,
    VIOLATION_RESTRICTED_AREA,
)
from app.detection.adapter import (
    Detection,
    filter_detections_by_confidence,
    map_class_name,
    reset_dynamic_label_aliases,
    set_dynamic_label_aliases,
)
from app.detection.detector import compute_inference_conf
from app.main import _build_violation_event
from app.rules.catalog import (
    EffectiveRuleConfig,
    RuleCatalogRegistry,
    RuleDefinition,
    rule_catalog_registry,
)
from app.rules.confirmation import ViolationConfirmation
from app.rules.deduplication import ViolationDeduplicator
from app.rules.engine import RuleEngine, default_rule_engine
from app.rules.safety import COMPLIANT, VIOLATION_CANDIDATE, evaluate
from app.rules.schedule import RuleSchedule, is_rule_active_at
from app.video.visualizer import draw_detections


def D(cls: str, x1: int, y1: int, x2: int, y2: int, tid=1, conf: float = 0.9) -> Detection:
    return Detection(class_name=cls, confidence=conf, bbox=(x1, y1, x2, y2), track_id=tid)


def test_dynamic_catalog_excludes_negative_aliases_for_absence_rules():
    """Đảm bảo alias phủ định (`no_hardhat`, `no_gloves`) KHÔNG BAO GIỜ bị ánh xạ sang lớp dương tính ở chế độ ABSENCE."""
    reg = RuleCatalogRegistry()
    alias_map = reg.build_class_alias_map()

    # Alias dương tính ánh xạ đúng
    assert alias_map["hardhat"] == "helmet"
    assert alias_map["safetyhelmet"] == "helmet"
    assert alias_map["gloves"] == "safety_gloves"
    assert alias_map["goggles"] == "safety_goggles"
    assert alias_map["boots"] == "safety_boots"
    assert alias_map["harness"] == "safety_harness"

    # Alias phủ định KHÔNG được ánh xạ thành helmet/vest/gloves dương tính
    assert "nohardhat" not in alias_map
    assert "novest" not in alias_map
    assert "nogloves" not in alias_map
    assert "noglove" not in alias_map
    assert "nogoggles" not in alias_map
    assert "noboots" not in alias_map
    assert "noharness" not in alias_map

    # Ở chế độ PRESENCE (VD model train trực tiếp class no_gloves hoặc fire/smoke) thì ánh xạ bình thường
    reg.update_from_api_payload([
        {
            "code": "NO_GLOVES_DIRECT",
            "category": RULE_CATEGORY_PPE,
            "displayNameVi": "Không đeo găng tay",
            "aiStrategyType": STRATEGY_PPE_BODY_REGION,
            "aiRuleMetadata": {
                "targetClass": "no_gloves",
                "aliases": ["no_glove", "bare_hands"],
                "bodyRegion": "hands",
                "presenceMode": PRESENCE_MODE_PRESENCE,
            },
            "defaultParams": {"enabled": True, "confirmationSeconds": 2, "cooldownSeconds": 30, "minConfidence": 0.45},
        },
        {
            "code": VIOLATION_FIRE_SMOKE,
            "category": RULE_CATEGORY_HAZARD,
            "displayNameVi": "Phát hiện cháy khói",
            "aiStrategyType": STRATEGY_STANDALONE_EVENT,
            "aiRuleMetadata": {
                "targetClass": "fire",
                "targetClasses": ["fire", "smoke"],
                "aliases": ["flame", "wildfire"],
                "presenceMode": PRESENCE_MODE_PRESENCE,
            },
            "defaultParams": {"enabled": True, "confirmationSeconds": 1, "cooldownSeconds": 15, "minConfidence": 0.5},
        },
    ])
    presence_map = reg.build_class_alias_map()
    assert presence_map["nogloves"] == "no_gloves"
    assert presence_map["barehands"] == "no_gloves"
    assert presence_map["flame"] == "fire"
    assert presence_map["smoke"] == "smoke"


def test_adapter_dynamic_aliases_and_cleanup():
    try:
        reg = RuleCatalogRegistry()
        set_dynamic_label_aliases(reg.build_class_alias_map(extra_supported_classes=["fire", "smoke"]))
        assert map_class_name("Safety-Gloves") == "safety_gloves"
        assert map_class_name("Goggles") == "safety_goggles"
        assert map_class_name("Safety_Boots") == "safety_boots"
        assert map_class_name("Fire") == "fire"
        assert map_class_name("NO-Hardhat") is None  # Không bao giờ nhận nhầm thành helmet!
        assert map_class_name("dog") is None
    finally:
        reset_dynamic_label_aliases()


def test_generic_body_region_associator_for_extended_ppe():
    """Ghép 1-1 cho đủ 4 PPE mở rộng (găng tay, kính, giày, dây đai) + SEC-15 sentinel -1."""
    person = D("person", 200, 100, 320, 500, tid=10, conf=0.95)  # w=120, h=400
    goggles = D("safety_goggles", 240, 130, 285, 160, tid=None, conf=0.62)  # face (y ~ 15%)
    gloves = D("safety_gloves", 185, 290, 215, 330, tid=22, conf=0.48)      # hands (sát biên trái)
    boots = D("safety_boots", 230, 445, 290, 498, tid=None, conf=0.58)      # feet (y ~ 86%..99%)
    harness = D("safety_harness", 225, 210, 295, 350, tid=33, conf=0.72)    # torso

    rules = [
        rule_catalog_registry.parse_effective_rule_item({"code": VIOLATION_NO_GOGGLES, "enabled": True}),
        rule_catalog_registry.parse_effective_rule_item({"code": VIOLATION_NO_GLOVES, "enabled": True}),
        rule_catalog_registry.parse_effective_rule_item({"code": VIOLATION_NO_BOOTS, "enabled": True}),
        rule_catalog_registry.parse_effective_rule_item({"code": VIOLATION_NO_HARNESS, "enabled": True}),
    ]
    active = [r for r in rules if r is not None]
    specs = default_rule_engine.build_ppe_specs(active)
    assocs = associate([person, goggles, gloves, boots, harness], ppe_specs=specs)

    assert len(assocs) == 1
    a = assocs[0]
    assert a.has_item("safety_goggles") and a.get_item_track_id("safety_goggles") == -1  # SEC-15 sentinel
    assert a.has_item("safety_gloves") and a.get_item_track_id("safety_gloves") == 22
    assert a.has_item("safety_boots") and a.get_item_track_id("safety_boots") == -1
    assert a.has_item("safety_harness") and a.get_item_track_id("safety_harness") == 33

    # Đủ toàn bộ 4 PPE -> COMPLIANT
    states_ok = evaluate(
        [person, goggles, gloves, boots, harness],
        assocs,
        1000,
        1000,
        rule_configs=active,
    )
    assert states_ok[0].status == COMPLIANT

    # Thiếu găng tay & giày -> VIOLATION_CANDIDATE đúng 2 mã
    assocs_missing = associate([person, goggles, harness], ppe_specs=specs)
    states_missing = evaluate(
        [person, goggles, harness],
        assocs_missing,
        1000,
        1000,
        rule_configs=active,
    )
    assert states_missing[0].status == VIOLATION_CANDIDATE
    assert set(states_missing[0].violations) == {VIOLATION_NO_GLOVES, VIOLATION_NO_BOOTS}


def test_ppe_body_region_presence_mode_and_roi_scoping():
    """Kiểm tra chế độ PRESENCE (class vi phạm trực tiếp) và ràng buộc PPE theo ROI."""
    person_in = D("person", 100, 100, 220, 450, tid=1, conf=0.9)    # foot=(160, 450) -> trong ROI
    person_out = D("person", 600, 100, 720, 450, tid=2, conf=0.9)   # foot=(660, 450) -> ngoài ROI
    no_glove_box = D("no_gloves", 95, 270, 130, 320, tid=50, conf=0.7)

    roi_welding = [(50, 350), (300, 350), (300, 500), (50, 500)]
    rule_presence = EffectiveRuleConfig(
        code="NO_GLOVES",
        category=RULE_CATEGORY_PPE,
        display_name_vi="Thiếu găng tay hàn",
        ai_strategy_type=STRATEGY_PPE_BODY_REGION,
        ai_rule_metadata={
            "targetClass": "no_gloves",
            "bodyRegion": "hands",
            "presenceMode": PRESENCE_MODE_PRESENCE,
        },
        enabled=True,
        confirmation_seconds=2.0,
        cooldown_seconds=30.0,
        min_confidence=0.45,
        extra_params={"requiredInRoiIds": ["roi-welding-01"]},
    )
    specs = default_rule_engine.build_ppe_specs([rule_presence])
    assocs = associate([person_in, person_out, no_glove_box], ppe_specs=specs)
    states = evaluate(
        [person_in, person_out, no_glove_box],
        assocs,
        1000,
        1000,
        roi_polygons=[roi_welding],
        roi_ids=["roi-welding-01"],
        rule_configs=[rule_presence],
    )
    by_pid = {s.person_track_id: s for s in states}
    assert by_pid[1].status == VIOLATION_CANDIDATE and by_pid[1].violations == ["NO_GLOVES"]
    assert by_pid[2].status == COMPLIANT


def test_polygon_roi_people_count_limit_strategy():
    """Chiến lược POLYGON_ROI chế độ PEOPLE_COUNT_LIMIT phát hiện quá tải người trong vùng."""
    roi = [(50, 50), (500, 50), (500, 600), (50, 600)]
    p1 = D("person", 100, 100, 180, 400, tid=1)
    p2 = D("person", 200, 100, 280, 400, tid=2)
    p3 = D("person", 300, 100, 380, 400, tid=3)

    count_rule = EffectiveRuleConfig(
        code=VIOLATION_PEOPLE_COUNT_LIMIT,
        category=RULE_CATEGORY_ZONE,
        display_name_vi="Quá tải số lượng người",
        ai_strategy_type=STRATEGY_POLYGON_ROI,
        enabled=True,
        confirmation_seconds=2.0,
        cooldown_seconds=60.0,
        min_confidence=0.5,
        effective_severity=SEVERITY_HIGH,
        extra_params={"maxPersons": 2},
    )

    # 2 người <= maxPersons=2 -> không vi phạm
    a2 = associate([p1, p2])
    st2 = evaluate([p1, p2], a2, 1000, 1000, roi_polygons=[roi], rule_configs=[count_rule])
    assert all(s.status == COMPLIANT for s in st2)

    # 3 người > maxPersons=2 -> phát ứng viên cấp vùng (entity_id < 0)
    a3 = associate([p1, p2, p3])
    st3 = evaluate([p1, p2, p3], a3, 1000, 1000, roi_polygons=[roi], rule_configs=[count_rule])
    zone_states = [s for s in st3 if s.person_track_id < 0]
    assert len(zone_states) == 1
    assert zone_states[0].violations == [VIOLATION_PEOPLE_COUNT_LIMIT]
    assert zone_states[0].violation_details[VIOLATION_PEOPLE_COUNT_LIMIT].extra["personCount"] == 3


def test_standalone_fire_smoke_end_to_end_confirmation_and_event():
    """Chiến lược STANDALONE_EVENT phát hiện FIRE_SMOKE không cần người, xác nhận sau 1s, cooldown 15s."""
    fire_rule = EffectiveRuleConfig(
        code=VIOLATION_FIRE_SMOKE,
        category=RULE_CATEGORY_HAZARD,
        display_name_vi="Phát hiện cháy khói",
        ai_strategy_type=STRATEGY_STANDALONE_EVENT,
        ai_rule_metadata={"targetClass": "fire", "targetClasses": ["fire", "smoke"], "presenceMode": PRESENCE_MODE_PRESENCE},
        enabled=True,
        confirmation_seconds=1.0,
        cooldown_seconds=15.0,
        min_confidence=0.50,
        effective_severity=SEVERITY_CRITICAL,
    )
    fire_det = D("fire", 400, 300, 520, 460, tid=None, conf=0.82)
    conf = ViolationConfirmation(duration_map={VIOLATION_FIRE_SMOKE: 1.0})
    dedup = ViolationDeduplicator(camera_id="CAM-FIRE-01", cooldown_s=30.0, cooldown_map={VIOLATION_FIRE_SMOKE: 15.0})

    confirmed_all = []
    for t in (0.0, 0.5, 1.0):
        states = evaluate([fire_det], [], 1280, 720, rule_configs=[fire_rule])
        confirmed_all.extend(conf.update(t, states, detections=[fire_det]))

    assert len(confirmed_all) == 1
    assert confirmed_all[0].violation_type == VIOLATION_FIRE_SMOKE
    assert confirmed_all[0].violation_bbox == (400, 300, 520, 460)

    deduped = dedup.filter(confirmed_all, [fire_det], 1.0)
    assert len(deduped) == 1

    ev_contract = _build_violation_event(
        ev=deduped[0],
        frame_w=1280,
        frame_h=720,
        snapshot_url="http://minio:9000/ppe-evidences/evidences/s/c/f.jpg",
        all_detections=[fire_det],
        model_name="yolo11s_hazard.pt",
        model_version_id="01950000-0000-7000-8000-000000000011",
        zone_id="01950000-0000-7000-8000-000000000022",
        rule_config=fire_rule,
        cooldown_s=15.0,
    )
    assert ev_contract.violations[0].violationType == VIOLATION_FIRE_SMOKE
    assert ev_contract.violations[0].severity == SEVERITY_CRITICAL
    assert ev_contract.violations[0].box is not None and ev_contract.violations[0].box.x == 400.0
    assert ev_contract.metadata is not None
    assert ev_contract.metadata.ruleCategory == RULE_CATEGORY_HAZARD
    assert ev_contract.metadata.modelVersionId == "01950000-0000-7000-8000-000000000011"
    assert ev_contract.metadata.zoneId == "01950000-0000-7000-8000-000000000022"
    assert ev_contract.metadata.cooldownDurationMs == 15000


def test_pose_behavior_fall_detected_direct_and_heuristic():
    """Chiến lược POSE_BEHAVIOR phát hiện té ngã cả bằng class `fall` lẫn aspect-ratio nằm ngang."""
    # Trường hợp 1: heuristic nằm ngang (w=260, h=120 -> aspect 2.17 >= 1.35)
    p_fallen = D("person", 200, 400, 460, 520, tid=7, conf=0.88)
    p_standing = D("person", 600, 150, 700, 500, tid=8, conf=0.92)
    fall_rule = EffectiveRuleConfig(
        code=VIOLATION_FALL_DETECTED,
        category=RULE_CATEGORY_BEHAVIOR,
        display_name_vi="Phát hiện té ngã",
        ai_strategy_type=STRATEGY_POSE_BEHAVIOR,
        ai_rule_metadata={"targetClass": "person"},
        enabled=True,
        confirmation_seconds=1.5,
        cooldown_seconds=20.0,
        min_confidence=0.55,
        effective_severity=SEVERITY_CRITICAL,
        extra_params={"enableAspectRatioHeuristic": True, "fallAspectRatioMin": 1.35},
    )
    assocs = associate([p_fallen, p_standing])
    states = evaluate([p_fallen, p_standing], assocs, 1000, 1000, rule_configs=[fall_rule])
    by_pid = {s.person_track_id: s for s in states}
    assert by_pid[7].status == VIOLATION_CANDIDATE and by_pid[7].violations == [VIOLATION_FALL_DETECTED]
    assert by_pid[8].status == COMPLIANT

    # Trường hợp 2: class `fall` trực tiếp
    fall_cls_rule = EffectiveRuleConfig(
        code=VIOLATION_FALL_DETECTED,
        category=RULE_CATEGORY_BEHAVIOR,
        ai_strategy_type=STRATEGY_POSE_BEHAVIOR,
        ai_rule_metadata={"targetClass": "fall"},
        enabled=True,
        min_confidence=0.50,
    )
    fall_det = D("fall", 210, 405, 450, 515, tid=99, conf=0.84)
    states2 = evaluate([p_fallen, fall_det], [assocs[0]], 1000, 1000, rule_configs=[fall_cls_rule])
    assert states2[0].status == VIOLATION_CANDIDATE and states2[0].violations == [VIOLATION_FALL_DETECTED]


def test_schedule_evaluator_daytime_overnight_and_24_7():
    """Kiểm tra lịch ca làm việc: 24/7 (rỗng), ca ngày, ca qua đêm và thứ trong tuần (JS 0=CN..6=T7)."""
    assert is_rule_active_at([]) is True

    # Ca ngày Thứ 2..Thứ 6 (1..5), 06:00 -> 22:00 giờ VN (UTC+7)
    day_shift = [RuleSchedule(days_of_week=(1, 2, 3, 4, 5), start_time="06:00", end_time="22:00", timezone_name="Asia/Ho_Chi_Minh")]
    # Thứ 3 (2026-12-29) 10:00 giờ VN = 03:00 UTC -> active
    assert is_rule_active_at(day_shift, datetime(2026, 12, 29, 3, 0, tzinfo=timezone.utc)) is True
    # Thứ 3 23:00 giờ VN = 16:00 UTC -> inactive
    assert is_rule_active_at(day_shift, datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc)) is False
    # Chủ Nhật (2026-12-27, JS day=0) 10:00 giờ VN -> inactive
    assert is_rule_active_at(day_shift, datetime(2026, 12, 27, 3, 0, tzinfo=timezone.utc)) is False

    # Ca đêm Thứ 2 (JS day=1) 22:00 -> 06:00 sáng Thứ 3
    night_shift = [RuleSchedule(days_of_week=(1,), start_time="22:00", end_time="06:00", timezone_name="Asia/Ho_Chi_Minh")]
    # Thứ 2 (2026-12-28) 23:30 VN = 16:30 UTC -> active
    assert is_rule_active_at(night_shift, datetime(2026, 12, 28, 16, 30, tzinfo=timezone.utc)) is True
    # Thứ 3 (2026-12-29) 02:00 VN = Thứ 2 19:00 UTC -> vẫn thuộc ca đêm bắt đầu tối Thứ 2 -> active
    assert is_rule_active_at(night_shift, datetime(2026, 12, 28, 19, 0, tzinfo=timezone.utc)) is True
    # Thứ 3 (2026-12-29) 07:00 VN = Thứ 3 00:00 UTC -> hết ca -> inactive
    assert is_rule_active_at(night_shift, datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc)) is False


def test_per_class_confidence_and_visualizer_dynamic_rendering():
    """Đảm bảo class_conf_map giữ PPE nhỏ (găng tay 0.48) trong khi lọc helmet (0.80) và vẽ được không lỗi."""
    r_helmet = rule_catalog_registry.parse_effective_rule_item({"code": VIOLATION_NO_HELMET, "enabled": True, "minConfidence": 0.80})
    r_gloves = rule_catalog_registry.parse_effective_rule_item({"code": VIOLATION_NO_GLOVES, "enabled": True, "minConfidence": 0.45})
    assert r_helmet is not None and r_gloves is not None

    conf_map = default_rule_engine.build_class_conf_map([r_helmet, r_gloves])
    assert conf_map["helmet"] == 0.80
    assert conf_map["safety_gloves"] == 0.45
    assert compute_inference_conf(0.80, 0.50, conf_map) == 0.45

    raw_dets = [
        D("person", 100, 100, 220, 480, tid=1, conf=0.65),
        D("helmet", 120, 105, 190, 150, tid=2, conf=0.60),        # bị loại vì < 0.80
        D("safety_gloves", 95, 290, 125, 330, tid=3, conf=0.48), # được giữ vì >= 0.45
    ]
    kept = filter_detections_by_confidence(raw_dets, default_conf=0.80, class_conf_map=conf_map, person_conf=0.50)
    assert [d.class_name for d in kept] == ["person", "safety_gloves"]

    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    enabled_cls = default_rule_engine.build_enabled_classes([r_helmet, r_gloves])
    out = draw_detections(frame, kept, enabled_classes=enabled_cls)
    assert out.shape == (600, 800, 3)
