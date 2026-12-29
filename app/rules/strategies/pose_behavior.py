"""Chiến lược POSE_BEHAVIOR — Phát hiện hành vi nguy hiểm (té ngã FALL_DETECTED, ...).

Hỗ trợ 2 nguồn tín hiệu:
1. Lớp phát hiện trực tiếp từ model (VD: `fall`, `person_fallen`) -> gắn vào người chồng lấn
   lớn nhất hoặc phát sự kiện độc lập nếu không có box `person` tương ứng.
2. Heuristic tỷ lệ khung hình nằm ngang (`w / h >= fallAspectRatioMin`, mặc định 1.35)
   trên đối tượng `person` hợp lệ khi rule bật `enableAspectRatioHeuristic` (hoặc khi
   `targetClass` là `person`/rỗng cho quy tắc `FALL_DETECTED`), sẵn sàng mở rộng nhận
   keypoints từ model YOLO-Pose phụ ở GĐ 4.
"""

from __future__ import annotations

from app.config import (
    MIN_PERSON_HEIGHT_PX,
    PERSON_CONFIDENCE_THRESHOLD,
    PERSON_EDGE_MARGIN_PX,
)
from app.constants import STRATEGY_POSE_BEHAVIOR, VIOLATION_FALL_DETECTED
from app.detection.adapter import PERSON
from app.rules.catalog import EffectiveRuleConfig
from app.rules.strategies.base import (
    RuleEvalContext,
    RuleStrategy,
    StrategyResult,
    ViolationCandidateDetail,
    stable_synthetic_entity_id,
    to_bbox4,
)


def _iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return (inter / denom) if denom > 0 else 0.0


class PoseBehaviorStrategy(RuleStrategy):
    strategy_type = STRATEGY_POSE_BEHAVIOR

    def evaluate(
        self,
        rules: list[EffectiveRuleConfig],
        ctx: RuleEvalContext,
    ) -> StrategyResult:
        result = StrategyResult()
        if not rules:
            return result

        for rule in rules:
            target_cls = rule.target_class
            extra = rule.extra_params or {}
            meta = rule.ai_rule_metadata or {}

            # 1. Phát hiện trực tiếp từ lớp hành vi riêng (VD: "fall", "fallen_person")
            if target_cls and target_cls != PERSON:
                behavior_dets = [
                    d
                    for d in ctx.detections
                    if str(getattr(d, "class_name", "") or "").strip().lower() == target_cls
                    and float(getattr(d, "confidence", 0.0)) >= float(rule.min_confidence)
                ]
                for det in behavior_dets:
                    best_pid = None
                    best_iou = 0.0
                    for pid, p_det in ctx.person_map.items():
                        ov = _iou(det.bbox, p_det.bbox)
                        if ov > best_iou:
                            best_iou = ov
                            best_pid = pid

                    if best_pid is not None and best_iou >= 0.15:
                        result.add_person_violation(
                            best_pid,
                            rule.code,
                            ViolationCandidateDetail(
                                entity_id=best_pid,
                                rule_code=rule.code,
                                bbox=to_bbox4(det.bbox),
                                confidence=float(det.confidence),
                                extra={"detectedClass": det.class_name, "mode": "direct_class"},
                            ),
                        )
                    else:
                        eid = (
                            int(det.track_id)
                            if getattr(det, "track_id", None) is not None
                            else stable_synthetic_entity_id(-3000, rule.code)
                        )
                        result.standalone_candidates.append(
                            ViolationCandidateDetail(
                                entity_id=eid,
                                rule_code=rule.code,
                                bbox=to_bbox4(det.bbox),
                                confidence=float(det.confidence),
                                extra={"detectedClass": det.class_name, "mode": "direct_class"},
                            )
                        )

            # 2. Heuristic tư thế nằm ngang (cho FALL_DETECTED hoặc khi cấu hình tường minh)
            enable_heuristic = bool(
                extra.get(
                    "enableAspectRatioHeuristic",
                    meta.get(
                        "enableAspectRatioHeuristic",
                        rule.code == VIOLATION_FALL_DETECTED and target_cls in ("", PERSON),
                    ),
                )
            )
            if not enable_heuristic:
                continue

            try:
                min_aspect = float(
                    extra.get(
                        "fallAspectRatioMin",
                        meta.get("fallAspectRatioMin", 1.35),
                    )
                )
            except (TypeError, ValueError):
                min_aspect = 1.35

            try:
                min_torso_angle = float(
                    extra.get(
                        "fallTorsoAngleMinDeg",
                        meta.get("fallTorsoAngleMinDeg", 55.0),
                    )
                )
            except (TypeError, ValueError):
                min_torso_angle = 55.0

            m = PERSON_EDGE_MARGIN_PX
            for assoc in ctx.associations:
                person = ctx.person_map.get(assoc.person_track_id)
                if person is None:
                    continue
                if float(person.confidence) < max(PERSON_CONFIDENCE_THRESHOLD, float(rule.min_confidence)):
                    continue

                # 2a. Tín hiệu keypoints từ model YOLO-Pose phụ (Phase 4)
                person_extra = getattr(person, "extra", None)
                pose_info = person_extra.get("pose") if isinstance(person_extra, dict) else None
                if isinstance(pose_info, dict):
                    torso_angle = pose_info.get("torso_angle_deg")
                    is_horiz = bool(pose_info.get("is_horizontal", False))
                    if (
                        isinstance(torso_angle, (int, float))
                        and float(torso_angle) >= min_torso_angle
                    ) or is_horiz:
                        result.add_person_violation(
                            assoc.person_track_id,
                            rule.code,
                            ViolationCandidateDetail(
                                entity_id=assoc.person_track_id,
                                rule_code=rule.code,
                                bbox=to_bbox4(assoc.person_bbox),
                                confidence=float(person.confidence),
                                extra={
                                    "torsoAngleDeg": round(float(torso_angle), 2) if isinstance(torso_angle, (int, float)) else None,
                                    "mode": "pose_keypoints",
                                },
                            ),
                        )
                        continue

                # 2b. Heuristic tỷ lệ khung hình nằm ngang (fallback khi không có pose keypoints)
                x1, y1, x2, y2 = assoc.person_bbox
                w = float(x2 - x1)
                h = max(1.0, float(y2 - y1))
                # Bỏ qua người quá nhỏ hoặc bị cắt sát mép gây méo tỷ lệ khung hình
                if w < MIN_PERSON_HEIGHT_PX or h < 20.0:
                    continue
                if x1 <= m or x2 >= ctx.frame_w - m or y1 <= m:
                    continue
                aspect = w / h
                if aspect >= min_aspect:
                    result.add_person_violation(
                        assoc.person_track_id,
                        rule.code,
                        ViolationCandidateDetail(
                            entity_id=assoc.person_track_id,
                            rule_code=rule.code,
                            bbox=to_bbox4(assoc.person_bbox),
                            confidence=float(person.confidence),
                            extra={"aspectRatio": round(aspect, 2), "mode": "aspect_ratio_heuristic"},
                        ),
                    )

        return result
