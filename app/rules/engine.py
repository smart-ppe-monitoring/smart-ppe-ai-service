"""AI Rule Engine — Điều phối các Strategy đánh giá quy tắc an toàn theo danh mục động.

Nhiệm vụ:
1. Lọc danh sách `EffectiveRuleConfig` đang hiệu lực (enabled, chưa archived, hợp lệ lịch ca,
   và tùy chọn modelSupported).
2. Sinh tham số động cho tầng Inference (`class_conf_map`) và Association (`ppe_specs`).
3. Phân nhóm quy tắc theo `ai_strategy_type` và gọi từng `RuleStrategy` tương ứng.
4. Hợp nhất kết quả thành `list[PersonState]` (bao gồm cả ứng viên gắn người lẫn sự kiện
   độc lập/đếm người có `entity_id < 0`) để chuyển thẳng xuống `ViolationConfirmation`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional, Sequence

from app.association.associator import (
    UNKNOWN as ASSOC_UNKNOWN,
    BodyRegionSpec,
    build_body_region_spec,
)
from app.config import (
    MIN_PERSON_HEIGHT_PX,
    PERSON_CONFIDENCE_THRESHOLD,
)
from app.constants import (
    STATE_CANDIDATE,
    STATE_COMPLIANT,
    STATE_UNKNOWN,
    STRATEGY_PPE_BODY_REGION,
)
from app.detection.adapter import PERSON
from app.rules.catalog import EffectiveRuleConfig
from app.rules.schedule import is_rule_active_at
from app.rules.strategies import (
    BodyRegionPpeStrategy,
    PolygonRoiStrategy,
    PoseBehaviorStrategy,
    RuleEvalContext,
    RuleStrategy,
    StandaloneEventStrategy,
    ViolationCandidateDetail,
)


class RuleEngine:
    """Bộ điều phối Strategy Pattern cho toàn bộ quy tắc an toàn PPE & phi-PPE."""

    def __init__(self, strategies: Optional[Sequence[RuleStrategy]] = None):
        default_strategies: list[RuleStrategy] = [
            BodyRegionPpeStrategy(),
            PolygonRoiStrategy(),
            StandaloneEventStrategy(),
            PoseBehaviorStrategy(),
        ]
        chosen = list(strategies) if strategies is not None else default_strategies
        self._strategies: dict[str, RuleStrategy] = {
            s.strategy_type.upper(): s for s in chosen if s.strategy_type
        }

    def register_strategy(self, strategy: RuleStrategy) -> None:
        self._strategies[strategy.strategy_type.upper()] = strategy

    def get_active_rules(
        self,
        rule_configs: Sequence[EffectiveRuleConfig],
        *,
        now_dt: Optional[datetime] = None,
        enforce_model_support: bool = False,
    ) -> list[EffectiveRuleConfig]:
        active: list[EffectiveRuleConfig] = []
        for rule in rule_configs:
            if not rule.enabled or rule.is_archived:
                continue
            if enforce_model_support and not rule.model_supported:
                continue
            if not is_rule_active_at(rule.schedules, now_utc=now_dt):
                continue
            active.append(rule)
        return active

    def build_ppe_specs(
        self,
        active_rules: Sequence[EffectiveRuleConfig],
    ) -> dict[str, BodyRegionSpec]:
        """Tạo bản đồ `target_class -> BodyRegionSpec` cho `associator.associate(...)`."""
        specs: dict[str, BodyRegionSpec] = {}
        for rule in active_rules:
            if rule.ai_strategy_type != STRATEGY_PPE_BODY_REGION:
                continue
            target_cls = rule.target_class
            if not target_cls or target_cls == PERSON:
                continue
            if target_cls not in specs:
                specs[target_cls] = build_body_region_spec(rule.ai_rule_metadata)
        return specs

    def build_class_conf_map(
        self,
        active_rules: Sequence[EffectiveRuleConfig],
    ) -> dict[str, float]:
        """Tạo bản đồ ngưỡng tin cậy riêng cho từng lớp (lấy ngưỡng thấp nhất nếu nhiều rule dùng chung lớp)."""
        conf_map: dict[str, float] = {}
        for rule in active_rules:
            target_classes: list[str] = []
            if rule.target_class and rule.target_class != PERSON:
                target_classes.append(rule.target_class)
            extra_targets = (rule.ai_rule_metadata or {}).get(
                "targetClasses",
                (rule.ai_rule_metadata or {}).get("target_classes"),
            )
            if isinstance(extra_targets, (list, tuple)):
                for tc in extra_targets:
                    cleaned = str(tc or "").strip().lower()
                    if cleaned and cleaned != PERSON:
                        target_classes.append(cleaned)
            for cls_name in target_classes:
                prev = conf_map.get(cls_name)
                cand = float(rule.min_confidence)
                conf_map[cls_name] = cand if prev is None else min(prev, cand)
        return conf_map

    def build_enabled_classes(
        self,
        active_rules: Sequence[EffectiveRuleConfig],
    ) -> set[str]:
        """Tập lớp đối tượng được phép hiển thị bbox trên Visualizer."""
        classes: set[str] = {PERSON}
        for rule in active_rules:
            if rule.target_class:
                classes.add(rule.target_class)
            extra_targets = (rule.ai_rule_metadata or {}).get(
                "targetClasses",
                (rule.ai_rule_metadata or {}).get("target_classes"),
            )
            if isinstance(extra_targets, (list, tuple)):
                for tc in extra_targets:
                    cleaned = str(tc or "").strip().lower()
                    if cleaned:
                        classes.add(cleaned)
        return classes

    def evaluate(
        self,
        *,
        detections: list[Any],
        associations: list[Any],
        frame_w: int,
        frame_h: int,
        rule_configs: Sequence[EffectiveRuleConfig],
        roi_polygons: Optional[list[Any]] = None,
        roi_ids: Optional[list[Optional[str]]] = None,
        now_dt: Optional[datetime] = None,
        enforce_model_support: bool = False,
    ) -> list[Any]:
        from app.rules.safety import PersonState

        active_rules = self.get_active_rules(
            rule_configs,
            now_dt=now_dt,
            enforce_model_support=enforce_model_support,
        )
        person_map = {
            d.track_id: d
            for d in detections
            if getattr(d, "class_name", "") == PERSON and getattr(d, "track_id", None) is not None
        }
        ctx = RuleEvalContext(
            detections=detections,
            associations=associations,
            frame_w=frame_w,
            frame_h=frame_h,
            person_map=person_map,
            roi_polygons=list(roi_polygons or []),
            roi_ids=list(roi_ids or []),
            now_dt=now_dt,
        )

        grouped: dict[str, list[EffectiveRuleConfig]] = {}
        for rule in active_rules:
            grouped.setdefault(rule.ai_strategy_type.upper(), []).append(rule)

        person_violations: dict[int, list[str]] = {}
        person_unjudgeable: dict[int, list[str]] = {}
        person_details: dict[int, dict[str, ViolationCandidateDetail]] = {}
        standalone_by_entity: dict[int, list[ViolationCandidateDetail]] = {}

        for stype, rules_group in grouped.items():
            strategy = self._strategies.get(stype)
            if strategy is None:
                continue
            res = strategy.evaluate(rules_group, ctx)
            for pid, vlist in res.person_violations.items():
                bucket = person_violations.setdefault(pid, [])
                for code in vlist:
                    if code not in bucket:
                        bucket.append(code)
            for pid, ulist in res.person_unjudgeable.items():
                ubucket = person_unjudgeable.setdefault(pid, [])
                for lbl in ulist:
                    if lbl not in ubucket:
                        ubucket.append(lbl)
            for pid, dmap in res.person_details.items():
                person_details.setdefault(pid, {}).update(dmap)
            for sc in res.standalone_candidates:
                standalone_by_entity.setdefault(sc.entity_id, []).append(sc)

        states: list[PersonState] = []
        for a in associations:
            p = person_map.get(a.person_track_id)
            if p is None:
                continue
            bbox_h = a.person_bbox[3] - a.person_bbox[1]
            if bbox_h < MIN_PERSON_HEIGHT_PX:
                states.append(
                    PersonState(
                        a.person_track_id,
                        STATE_UNKNOWN,
                        reason=f"người quá nhỏ (< {MIN_PERSON_HEIGHT_PX}px)",
                    )
                )
                continue
            if p.confidence < PERSON_CONFIDENCE_THRESHOLD:
                states.append(
                    PersonState(
                        a.person_track_id,
                        STATE_UNKNOWN,
                        reason=f"confidence thấp ({p.confidence:.2f})",
                    )
                )
                continue
            if a.status == ASSOC_UNKNOWN:
                states.append(
                    PersonState(
                        a.person_track_id,
                        STATE_UNKNOWN,
                        reason="VI-04 không ghép được PPE",
                    )
                )
                continue

            vlist = person_violations.get(a.person_track_id, [])
            ulist = person_unjudgeable.get(a.person_track_id, [])
            details = person_details.get(a.person_track_id, {})
            if vlist:
                states.append(
                    PersonState(
                        a.person_track_id,
                        STATE_CANDIDATE,
                        violations=vlist,
                        violation_details=details,
                    )
                )
            elif not ulist:
                states.append(PersonState(a.person_track_id, STATE_COMPLIANT))
            else:
                states.append(
                    PersonState(
                        a.person_track_id,
                        STATE_UNKNOWN,
                        reason="bị cắt khung hoặc xoay ngang — không xét được: " + ", ".join(ulist),
                    )
                )

        # Gắn thêm các sự kiện vùng/khói lửa độc lập (entity_id âm) để đi qua Confirmation & Dedup
        for eid, detail_list in standalone_by_entity.items():
            codes: list[str] = []
            dmap = {}
            for det in detail_list:
                if det.rule_code not in codes:
                    codes.append(det.rule_code)
                dmap[det.rule_code] = det
            states.append(
                PersonState(
                    person_track_id=eid,
                    status=STATE_CANDIDATE,
                    violations=codes,
                    violation_details=dmap,
                )
            )

        return states


# Singleton RuleEngine mặc định
default_rule_engine = RuleEngine()
