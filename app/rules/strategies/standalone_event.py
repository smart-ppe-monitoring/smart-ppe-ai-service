"""Chiến lược STANDALONE_EVENT — Phát hiện sự kiện nguy hại độc lập không cần gắn người.

Phục vụ các quy tắc như FIRE_SMOKE (cháy/khói), SPILL (tràn hóa chất/dầu), vật cản nguy hiểm...
Mỗi sự kiện đạt ngưỡng `min_confidence` được đóng gói thành `ViolationCandidateDetail` mang
entity_id âm ổn định để đi qua đúng quy trình Temporal Confirmation & Cooldown theo từng rule.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.constants import STRATEGY_STANDALONE_EVENT
from app.rules.catalog import EffectiveRuleConfig
from app.rules.strategies.base import (
    RuleEvalContext,
    RuleStrategy,
    StrategyResult,
    ViolationCandidateDetail,
    stable_synthetic_entity_id,
    to_bbox4,
)


def _center_in_rois(bbox: tuple, roi_polygons: list[Any]) -> bool:
    if not roi_polygons:
        return True
    cx = float((bbox[0] + bbox[2]) / 2.0)
    cy = float((bbox[1] + bbox[3]) / 2.0)
    for poly in roi_polygons:
        pts = poly.get("points", []) if isinstance(poly, dict) else poly
        if not pts or len(pts) < 3:
            continue
        try:
            poly_np = np.array(pts, dtype=np.float32)
            if cv2.pointPolygonTest(poly_np, (cx, cy), False) >= 0:
                return True
        except Exception:
            continue
    return False


def _rule_target_classes(rule: EffectiveRuleConfig) -> set[str]:
    classes: set[str] = set()
    if rule.target_class:
        classes.add(rule.target_class)
    meta = rule.ai_rule_metadata or {}
    extra_targets = meta.get("targetClasses", meta.get("target_classes"))
    if isinstance(extra_targets, (list, tuple)):
        for tc in extra_targets:
            cleaned = str(tc or "").strip().lower()
            if cleaned:
                classes.add(cleaned)
    return classes


class StandaloneEventStrategy(RuleStrategy):
    strategy_type = STRATEGY_STANDALONE_EVENT

    def evaluate(
        self,
        rules: list[EffectiveRuleConfig],
        ctx: RuleEvalContext,
    ) -> StrategyResult:
        result = StrategyResult()
        if not rules:
            return result

        for rule in rules:
            target_classes = _rule_target_classes(rule)
            if not target_classes:
                continue
            only_inside_roi = bool((rule.extra_params or {}).get("onlyInsideRoi", False))

            matched = []
            for d in ctx.detections:
                cls_name = str(getattr(d, "class_name", "") or "").strip().lower()
                if cls_name not in target_classes:
                    continue
                if float(getattr(d, "confidence", 0.0)) < float(rule.min_confidence):
                    continue
                if only_inside_roi and ctx.roi_polygons and not _center_in_rois(d.bbox, ctx.roi_polygons):
                    continue
                matched.append(d)

            if not matched:
                continue

            best = max(matched, key=lambda item: float(getattr(item, "confidence", 0.0)))
            entity_id = stable_synthetic_entity_id(-2000, rule.code)
            result.standalone_candidates.append(
                ViolationCandidateDetail(
                    entity_id=entity_id,
                    rule_code=rule.code,
                    bbox=to_bbox4(best.bbox),
                    confidence=float(best.confidence),
                    extra={
                        "detectedClass": best.class_name,
                        "matchCount": len(matched),
                    },
                )
            )

        return result
