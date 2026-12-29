"""Chiến lược POLYGON_ROI — Giám sát xâm nhập vùng cấm & Đếm số lượng người vượt ngưỡng.

Hỗ trợ 2 chế độ:
1. Xâm nhập vùng cấm (`RESTRICTED_AREA` / mặc định): kiểm tra điểm chân P_foot = ((x1+x2)/2, y2)
   của từng người nằm bên trong đa giác ROI -> phát vi phạm gắn với person_track_id.
2. Đếm người vượt ngưỡng (`PEOPLE_COUNT_LIMIT` hoặc có `extraParams.maxPersons`): đếm số người
   hợp lệ bên trong từng đa giác ROI (hoặc toàn khung hình nếu không có ROI); nếu count > maxPersons
   -> phát ứng viên vi phạm cấp vùng (`entity_id = -1000 - roi_idx`) kèm `personCount` & `maxPersons`.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from app.config import (
    MIN_PERSON_HEIGHT_PX,
    PERSON_CONFIDENCE_THRESHOLD,
)
from app.constants import (
    STRATEGY_POLYGON_ROI,
    VIOLATION_PEOPLE_COUNT_LIMIT,
)
from app.rules.catalog import EffectiveRuleConfig
from app.rules.strategies.base import (
    RuleEvalContext,
    RuleStrategy,
    StrategyResult,
    ViolationCandidateDetail,
    to_bbox4,
)


def _normalize_polygons(raw_polygons: list[Any]) -> list[list[Any]]:
    if not raw_polygons:
        return []
    first = raw_polygons[0]
    if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[0], (int, float)):
        return [list(raw_polygons)]
    out: list[list[Any]] = []
    for poly in raw_polygons:
        pts = poly.get("points", []) if isinstance(poly, dict) else poly
        if isinstance(pts, (list, tuple)) and len(pts) >= 3:
            out.append(list(pts))
    return out


def _point_in_polygon(pt: tuple[float, float], poly: list[Any]) -> bool:
    try:
        poly_np = np.array(poly, dtype=np.float32)
        return bool(cv2.pointPolygonTest(poly_np, pt, False) >= 0)
    except Exception:
        return False


def _polygon_bbox(poly: list[Any]) -> Optional[tuple[int, int, int, int]]:
    try:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        if not xs or not ys:
            return None
        return (int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys))))
    except Exception:
        return None


def _filter_polygons_for_rule(rule: EffectiveRuleConfig, ctx: RuleEvalContext) -> list[tuple[int, list[Any]]]:
    polys = _normalize_polygons(ctx.roi_polygons)
    if not polys:
        return []
    req_ids = (rule.extra_params or {}).get("roiIds")
    if isinstance(req_ids, list) and req_ids and ctx.roi_ids:
        wanted = {str(r) for r in req_ids if r is not None}
        return [
            (idx, poly)
            for idx, (poly, rid) in enumerate(zip(polys, ctx.roi_ids))
            if rid is not None and str(rid) in wanted
        ]
    return list(enumerate(polys))


def _is_counting_rule(rule: EffectiveRuleConfig) -> bool:
    extra = rule.extra_params or {}
    mode = str(extra.get("mode") or rule.ai_rule_metadata.get("mode") or "").strip().upper()
    return (
        rule.code == VIOLATION_PEOPLE_COUNT_LIMIT
        or mode in ("COUNT", "COUNTING", "PEOPLE_COUNT")
        or "maxPersons" in extra
        or "max_persons" in extra
    )


class PolygonRoiStrategy(RuleStrategy):
    strategy_type = STRATEGY_POLYGON_ROI

    def evaluate(
        self,
        rules: list[EffectiveRuleConfig],
        ctx: RuleEvalContext,
    ) -> StrategyResult:
        result = StrategyResult()
        if not rules:
            return result

        # Lọc danh sách người hợp lệ trong frame
        valid_persons = []
        for assoc in ctx.associations:
            person = ctx.person_map.get(assoc.person_track_id)
            if person is None:
                continue
            bbox_h = assoc.person_bbox[3] - assoc.person_bbox[1]
            if bbox_h < MIN_PERSON_HEIGHT_PX or person.confidence < PERSON_CONFIDENCE_THRESHOLD:
                continue
            valid_persons.append((assoc, person))

        for rule in rules:
            indexed_polys = _filter_polygons_for_rule(rule, ctx)

            if _is_counting_rule(rule):
                extra = rule.extra_params or {}
                raw_max = extra.get("maxPersons", extra.get("max_persons", rule.ai_rule_metadata.get("maxPersons", 10)))
                try:
                    max_persons = max(0, int(raw_max))
                except (TypeError, ValueError):
                    max_persons = 10

                if indexed_polys:
                    for roi_idx, poly in indexed_polys:
                        in_roi = [
                            (a, p)
                            for a, p in valid_persons
                            if _point_in_polygon(
                                (float((a.person_bbox[0] + a.person_bbox[2]) / 2.0), float(a.person_bbox[3])),
                                poly,
                            )
                        ]
                        if len(in_roi) > max_persons:
                            avg_conf = sum(float(p.confidence) for _, p in in_roi) / max(1, len(in_roi))
                            result.standalone_candidates.append(
                                ViolationCandidateDetail(
                                    entity_id=-1000 - roi_idx,
                                    rule_code=rule.code,
                                    bbox=_polygon_bbox(poly),
                                    confidence=round(avg_conf, 3),
                                    extra={
                                        "personCount": len(in_roi),
                                        "maxPersons": max_persons,
                                        "roiIndex": roi_idx,
                                    },
                                )
                            )
                else:
                    # Không vẽ ROI riêng -> đếm trên toàn bộ khung hình
                    if len(valid_persons) > max_persons:
                        avg_conf = sum(float(p.confidence) for _, p in valid_persons) / max(1, len(valid_persons))
                        result.standalone_candidates.append(
                            ViolationCandidateDetail(
                                entity_id=-1000,
                                rule_code=rule.code,
                                bbox=(0, 0, max(1, ctx.frame_w), max(1, ctx.frame_h)),
                                confidence=round(avg_conf, 3),
                                extra={
                                    "personCount": len(valid_persons),
                                    "maxPersons": max_persons,
                                },
                            )
                        )
                continue

            # Chế độ Xâm nhập vùng cấm (mặc định)
            if not indexed_polys:
                continue
            for assoc, person in valid_persons:
                x1, _y1, x2, y2 = assoc.person_bbox
                foot_pt = (float((x1 + x2) / 2.0), float(y2))
                for roi_idx, poly in indexed_polys:
                    if _point_in_polygon(foot_pt, poly):
                        detail = ViolationCandidateDetail(
                            entity_id=assoc.person_track_id,
                            rule_code=rule.code,
                            bbox=to_bbox4(assoc.person_bbox),
                            confidence=float(person.confidence),
                            extra={"roiIndex": roi_idx},
                        )
                        result.add_person_violation(assoc.person_track_id, rule.code, detail)
                        break

        return result
