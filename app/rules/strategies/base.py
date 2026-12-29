"""Các giao diện cơ sở cho Strategy Pattern của AI Rule Engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from app.rules.catalog import EffectiveRuleConfig


@dataclass
class ViolationCandidateDetail:
    """Thông tin bổ sung cho một ứng viên vi phạm (đặc biệt cho sự kiện vùng/khói lửa/đếm người)."""
    entity_id: int
    rule_code: str
    bbox: Optional[tuple[int, int, int, int]] = None
    confidence: float = 0.9
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuleEvalContext:
    """Ngữ cảnh dùng chung cho mọi strategy trong một frame."""
    detections: list[Any]
    associations: list[Any]
    frame_w: int
    frame_h: int
    person_map: dict[int, Any]
    roi_polygons: list[Any] = field(default_factory=list)
    roi_ids: list[Optional[str]] = field(default_factory=list)
    now_dt: Optional[datetime] = None


@dataclass
class StrategyResult:
    """Kết quả đánh giá từ một strategy trên 1 frame."""
    person_violations: dict[int, list[str]] = field(default_factory=dict)
    person_unjudgeable: dict[int, list[str]] = field(default_factory=dict)
    person_details: dict[int, dict[str, ViolationCandidateDetail]] = field(default_factory=dict)
    standalone_candidates: list[ViolationCandidateDetail] = field(default_factory=list)

    def add_person_violation(
        self,
        person_track_id: int,
        rule_code: str,
        detail: Optional[ViolationCandidateDetail] = None,
    ) -> None:
        bucket = self.person_violations.setdefault(person_track_id, [])
        if rule_code not in bucket:
            bucket.append(rule_code)
        if detail is not None:
            self.person_details.setdefault(person_track_id, {})[rule_code] = detail

    def add_unjudgeable(self, person_track_id: int, label: str) -> None:
        bucket = self.person_unjudgeable.setdefault(person_track_id, [])
        if label not in bucket:
            bucket.append(label)


def to_bbox4(bbox: Any) -> tuple[int, int, int, int]:
    """Chuyển bbox 4 tọa độ bất kỳ sang tuple[int, int, int, int] chặt kiểu cho mypy."""
    return (
        int(round(float(bbox[0]))),
        int(round(float(bbox[1]))),
        int(round(float(bbox[2]))),
        int(round(float(bbox[3]))),
    )


def stable_synthetic_entity_id(base: int, key: str) -> int:
    """Sinh ID âm ổn định cho sự kiện không gắn với người cụ thể (khói lửa, đếm người)."""
    acc = 0
    for ch in str(key or ""):
        acc = (acc * 31 + ord(ch)) % 900
    return base - acc


class RuleStrategy(ABC):
    """Giao diện chung cho mỗi họ quy tắc trong AI Rule Engine."""
    strategy_type: str = ""

    @abstractmethod
    def evaluate(
        self,
        rules: list[EffectiveRuleConfig],
        ctx: RuleEvalContext,
    ) -> StrategyResult:
        """Đánh giá toàn bộ các quy tắc thuộc họ strategy này trên 1 frame."""
