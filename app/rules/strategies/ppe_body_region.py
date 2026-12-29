"""Chiến lược PPE_BODY_REGION — Kiểm tra trang bị bảo hộ gắn với từng vùng cơ thể của người.

Hỗ trợ:
- Mọi loại PPE động khai báo trong SafetyRuleCatalog (helmet, safety_vest, safety_gloves,
  safety_goggles, safety_boots, safety_harness, mask, ...).
- Hai chế độ:
  - ABSENCE: có người nhưng KHÔNG ghép được lớp mục tiêu -> vi phạm (VD: helmet -> NO_HELMET).
  - PRESENCE: ghép được lớp vi phạm trực tiếp -> vi phạm (VD: no_gloves -> NO_GLOVES).
- Ràng buộc tùy chọn theo ROI (`extraParams.onlyInsideRoi` hoặc `extraParams.requiredInRoiIds`).
- Bảo vệ chống phạt oan khi bị cắt mép khung hình hoặc người xoay ngang (profile view).
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from app.association.associator import UNKNOWN as ASSOC_UNKNOWN
from app.config import (
    MIN_PERSON_HEIGHT_PX,
    PERSON_CONFIDENCE_THRESHOLD,
    PERSON_EDGE_MARGIN_PX,
    PERSON_MIN_VISIBLE_WIDTH_PX,
    PERSON_PROFILE_ASPECT_RATIO_MIN,
)
from app.constants import (
    PRESENCE_MODE_PRESENCE,
    STRATEGY_PPE_BODY_REGION,
)
from app.rules.catalog import EffectiveRuleConfig
from app.rules.strategies.base import (
    RuleEvalContext,
    RuleStrategy,
    StrategyResult,
    ViolationCandidateDetail,
    to_bbox4,
)


def _foot_inside_polygons(person_bbox: tuple, polygons: list[Any]) -> bool:
    if not polygons:
        return False
    x1, _y1, x2, y2 = person_bbox
    foot_pt = (float((x1 + x2) / 2.0), float(y2))
    for poly in polygons:
        pts = poly.get("points", []) if isinstance(poly, dict) else poly
        if not pts or len(pts) < 3:
            continue
        try:
            poly_np = np.array(pts, dtype=np.float32)
            if cv2.pointPolygonTest(poly_np, foot_pt, False) >= 0:
                return True
        except Exception:
            continue
    return False


def _select_matching_rois(rule: EffectiveRuleConfig, ctx: RuleEvalContext) -> Optional[list[Any]]:
    extra = rule.extra_params or {}
    req_ids = extra.get("requiredInRoiIds", extra.get("roiIds"))
    only_inside = bool(extra.get("onlyInsideRoi", False))
    if not req_ids and not only_inside:
        return None
    if not ctx.roi_polygons:
        return []
    if isinstance(req_ids, list) and req_ids and ctx.roi_ids:
        wanted = {str(rid) for rid in req_ids if rid is not None}
        matched = [
            poly
            for poly, rid in zip(ctx.roi_polygons, ctx.roi_ids)
            if rid is not None and str(rid) in wanted
        ]
        return matched
    return list(ctx.roi_polygons)


def _is_region_judgeable(
    assoc: Any,
    rule: EffectiveRuleConfig,
    frame_w: int,
    frame_h: int,
) -> bool:
    x1, y1, x2, y2 = assoc.person_bbox
    w = max(0.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    aspect_ratio = w / h
    m = PERSON_EDGE_MARGIN_PX
    region = rule.body_region
    target_cls = rule.target_class
    is_absence = rule.presence_mode != PRESENCE_MODE_PRESENCE

    if region in ("head", "face"):
        return y1 > m
    if region == "torso":
        cut_side = (x1 <= m or x2 >= frame_w - m) and (w < PERSON_MIN_VISIBLE_WIDTH_PX)
        if is_absence:
            is_profile = (aspect_ratio < PERSON_PROFILE_ASPECT_RATIO_MIN) and (
                assoc.get_item_track_id(target_cls) is None
            )
            return (not cut_side) and (not is_profile)
        return not cut_side
    if region == "feet":
        return y2 < (frame_h - m)
    if region in ("hands", "full_body"):
        cut_side = (x1 <= m or x2 >= frame_w - m) and (w < PERSON_MIN_VISIBLE_WIDTH_PX)
        return not cut_side
    return True


class BodyRegionPpeStrategy(RuleStrategy):
    strategy_type = STRATEGY_PPE_BODY_REGION

    def evaluate(
        self,
        rules: list[EffectiveRuleConfig],
        ctx: RuleEvalContext,
    ) -> StrategyResult:
        result = StrategyResult()
        if not rules:
            return result

        for assoc in ctx.associations:
            person = ctx.person_map.get(assoc.person_track_id)
            if person is None:
                continue
            bbox_h = assoc.person_bbox[3] - assoc.person_bbox[1]
            if (
                bbox_h < MIN_PERSON_HEIGHT_PX
                or person.confidence < PERSON_CONFIDENCE_THRESHOLD
                or assoc.status == ASSOC_UNKNOWN
            ):
                continue

            for rule in rules:
                target_cls = rule.target_class
                if not target_cls:
                    continue

                scoped_rois = _select_matching_rois(rule, ctx)
                if scoped_rois is not None:
                    if not _foot_inside_polygons(assoc.person_bbox, scoped_rois):
                        continue

                if not _is_region_judgeable(assoc, rule, ctx.frame_w, ctx.frame_h):
                    result.add_unjudgeable(assoc.person_track_id, target_cls)
                    continue

                has_target = assoc.get_item_track_id(target_cls) is not None
                is_violation = has_target if rule.presence_mode == PRESENCE_MODE_PRESENCE else (not has_target)
                if is_violation:
                    item_conf = assoc.item_confidences.get(target_cls, person.confidence)
                    detail = ViolationCandidateDetail(
                        entity_id=assoc.person_track_id,
                        rule_code=rule.code,
                        bbox=to_bbox4(assoc.person_bbox),
                        confidence=float(item_conf if rule.presence_mode == PRESENCE_MODE_PRESENCE else person.confidence),
                        extra={"targetClass": target_cls, "bodyRegion": rule.body_region},
                    )
                    result.add_person_violation(assoc.person_track_id, rule.code, detail)

        return result
