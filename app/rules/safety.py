"""VI-05: Size filter + safety rules — trạng thái an toàn của từng người, từng frame.

Theo tài liệu Phase 2 & nâng cấp Strategy Pattern (Phase 3):
  - Person quá nhỏ (< 60px), confidence thấp hoặc bị che khuất -> UNKNOWN,
    không tự kết luận vi phạm (mục tiêu: giảm false alarm).
  - "Che khuất" dùng proxy: bbox chạm mép khung hình -> không xét luật ở phần bị cắt.
  - Khi truyền `rule_configs` (Phase 3): ủy quyền sang `RuleEngine` hỗ trợ 4 họ chiến lược
    (PPE_BODY_REGION, POLYGON_ROI, STANDALONE_EVENT, POSE_BEHAVIOR) và lịch ca `schedules[]`.
  - Khi không truyền `rule_configs`: giữ 100% đường chạy tương thích ngược cho caller & test cũ.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Sequence
import cv2
import numpy as np

from app.association.associator import UNKNOWN as ASSOC_UNKNOWN
from app.config import (
    MIN_PERSON_HEIGHT_PX,
    PERSON_CONFIDENCE_THRESHOLD,
    PERSON_EDGE_MARGIN_PX,
    PERSON_MIN_VISIBLE_WIDTH_PX,
    PERSON_PROFILE_ASPECT_RATIO_MIN,
    REQUIRED_PPE,
)
from app.detection.adapter import HELMET, PERSON, SAFETY_VEST
from app.constants import (
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
    VIOLATION_RESTRICTED_AREA,
    STATE_COMPLIANT,
    STATE_CANDIDATE,
    STATE_CONFIRMED,
    STATE_UNKNOWN,
)

# Re-export state constants from app.constants for backward compatibility
COMPLIANT = STATE_COMPLIANT
VIOLATION_CANDIDATE = STATE_CANDIDATE
CONFIRMED_VIOLATION = STATE_CONFIRMED  # trạng thái cuối do VI-06 gán
UNKNOWN = STATE_UNKNOWN

# Lớp PPE -> mã vi phạm tương ứng (legacy fallback)
_VIOLATION_BY_CLASS = {HELMET: VIOLATION_NO_HELMET, SAFETY_VEST: VIOLATION_NO_VEST}


def is_inside_roi(person_bbox, roi_polygons) -> bool:
    """Kiểm tra điểm chân (bottom-center) của người có nằm trong vùng nguy hiểm Polygon ROI không.

    Theo đề cương D08.pdf Mục 2.6 & Ví dụ 5:
    Điểm chân: P_foot = ((x1 + x2) / 2, y2).
    """
    if not roi_polygons:
        return False
    x1, y1, x2, y2 = person_bbox
    foot_x = float((x1 + x2) / 2.0)
    foot_y = float(y2)
    foot_pt = (foot_x, foot_y)

    polygons = roi_polygons
    if isinstance(roi_polygons, dict):
        polygons = [roi_polygons.get("points", [])]
    elif isinstance(roi_polygons, (list, tuple)):
        if len(roi_polygons) > 0:
            first = roi_polygons[0]
            if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[0], (int, float)):
                polygons = [roi_polygons]
            elif isinstance(first, dict):
                polygons = [p.get("points", []) for p in roi_polygons if "points" in p]

    for poly in polygons:
        if not poly or len(poly) < 3:
            continue
        try:
            poly_np = np.array(poly, dtype=np.float32)
            dist = cv2.pointPolygonTest(poly_np, foot_pt, False)
            if dist >= 0:
                return True
        except Exception:
            continue
    return False


@dataclass
class PersonState:
    """Trạng thái an toàn của một người (hoặc sự kiện vùng/độc lập) trong một frame."""
    person_track_id: int
    status: str = UNKNOWN  # COMPLIANT | VIOLATION_CANDIDATE | UNKNOWN
    violations: list = field(default_factory=list)  # ["NO_HELMET", ...]
    reason: str = ""  # lý do UNKNOWN (quá nhỏ / confidence thấp / bị cắt khung)
    violation_details: dict[str, Any] = field(default_factory=dict)


def _judgeable(assoc, frame_w, frame_h=None, active_classes=None):
    """Mỗi luật PPE lõi có xét được không (giữ tương thích ngược cho caller cũ)."""
    x1, y1, x2, y2 = assoc.person_bbox
    w = x2 - x1
    h = max(1, y2 - y1)
    aspect_ratio = w / h
    m = PERSON_EDGE_MARGIN_PX
    classes = active_classes if active_classes is not None else REQUIRED_PPE
    out = {}
    for cls in classes:
        if cls == HELMET:
            out[cls] = y1 > m
        elif cls == SAFETY_VEST:
            cut_side = (x1 <= m or x2 >= frame_w - m) and (w < PERSON_MIN_VISIBLE_WIDTH_PX)
            is_profile = (aspect_ratio < PERSON_PROFILE_ASPECT_RATIO_MIN) and (assoc.vest_track_id is None)
            out[cls] = (not cut_side) and (not is_profile)
        else:
            out[cls] = True
    return out


def evaluate(
    detections,
    associations,
    frame_w,
    frame_h,
    required_ppe=None,
    enable_no_helmet: bool = True,
    enable_no_vest: bool = True,
    roi_polygons=None,
    enable_restricted_area: bool = True,
    *,
    rule_configs: Optional[Sequence[Any]] = None,
    roi_ids: Optional[list[Optional[str]]] = None,
    now_dt: Optional[datetime] = None,
    enforce_model_support: bool = False,
):
    """Tính trạng thái VI-05 cho từng người (và sự kiện vùng/độc lập) trong một frame.

    Hỗ trợ đồng thời:
      - `rule_configs` (Phase 3): danh sách `EffectiveRuleConfig` chạy qua Strategy RuleEngine.
      - Các tham số phẳng cũ (`required_ppe`, `enable_no_helmet`, `enable_no_vest`, `enable_restricted_area`).
    """
    if rule_configs is not None:
        from app.rules.engine import default_rule_engine
        return default_rule_engine.evaluate(
            detections=detections,
            associations=associations,
            frame_w=frame_w,
            frame_h=frame_h,
            rule_configs=rule_configs,
            roi_polygons=roi_polygons,
            roi_ids=roi_ids,
            now_dt=now_dt,
            enforce_model_support=enforce_model_support,
        )

    if required_ppe is not None:
        active_required = list(required_ppe)
    else:
        active_required = []
        if enable_no_helmet:
            active_required.append(HELMET)
        if enable_no_vest:
            active_required.append(SAFETY_VEST)

    persons = {d.track_id: d for d in detections
               if d.class_name == PERSON and d.track_id is not None}
    states = []
    for a in associations:
        p = persons.get(a.person_track_id)
        if p is None:
            continue
        bbox_h = a.person_bbox[3] - a.person_bbox[1]
        if bbox_h < MIN_PERSON_HEIGHT_PX:
            states.append(PersonState(a.person_track_id, UNKNOWN,
                                      reason=f"người quá nhỏ (< {MIN_PERSON_HEIGHT_PX}px)"))
            continue
        if p.confidence < PERSON_CONFIDENCE_THRESHOLD:
            states.append(PersonState(a.person_track_id, UNKNOWN,
                                      reason=f"confidence thấp ({p.confidence:.2f})"))
            continue
        if a.status == ASSOC_UNKNOWN:
            states.append(PersonState(a.person_track_id, UNKNOWN,
                                      reason="VI-04 không ghép được PPE"))
            continue

        judgeable = _judgeable(a, frame_w, frame_h, active_required)
        violations = []
        unjudgeable = []
        for cls in active_required:
            if not judgeable.get(cls, True):
                unjudgeable.append(cls)
                continue
            missing = not a.has_item(cls)
            if missing:
                violations.append(_VIOLATION_BY_CLASS.get(cls, f"NO_{cls.upper()}"))

        # Check restricted area intrusion if enabled and roi_polygons provided
        if enable_restricted_area and roi_polygons:
            if is_inside_roi(a.person_bbox, roi_polygons):
                violations.append(VIOLATION_RESTRICTED_AREA)

        if violations:
            states.append(PersonState(a.person_track_id, VIOLATION_CANDIDATE, violations))
        elif not unjudgeable:
            states.append(PersonState(a.person_track_id, COMPLIANT))
        else:
            states.append(PersonState(a.person_track_id, UNKNOWN,
                                      reason="bị cắt khung hoặc xoay ngang — không xét được: " + ", ".join(unjudgeable)))
    return states
