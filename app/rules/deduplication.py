"""VI-07: Chống trùng — cooldown cấu hình riêng theo từng quy tắc, khóa (cameraId, canonical_person_id, violationType).

Phase 3 nâng cấp:
  - Hỗ trợ `cooldown_map: dict[str, float]` cho cooldown độc lập từng loại vi phạm
    (VD: NO_HELMET=30s, NO_GLOVES=45s, FIRE_SMOKE=15s, PEOPLE_COUNT_LIMIT=60s).
  - Truyền tiếp `violation_bbox`, `violation_confidence`, `extra` cho sự kiện vùng/khói lửa.
  - Bổ sung `reset_rules(rule_codes)` nếu cần xóa cooldown chọn lọc.
"""
import uuid
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from app.config import (
    COOLDOWN_DURATION_S,
    DEFAULT_CAMERA_ID,
    ID_SWITCH_GRACE_S,
    ID_SWITCH_MAX_DIST_RATIO,
)
from app.detection.adapter import PERSON
from app.rules.catalog import normalize_rule_code


@dataclass
class ViolationEvent:
    """Sự kiện vi phạm cuối cùng được phát đi (đầu vào cho VI-08 snapshot / VI-09 contract)."""
    event_id: str
    camera_id: str
    person_track_id: int          # track_id hiện tại tại thời điểm phát (hoặc ID âm cho sự kiện vùng/độc lập)
    canonical_person_id: int      # id ổn định qua các lần đổi track ID
    violation_type: str
    start_t: float
    confirmed_t: float
    duration_s: float
    reference_frame: object = None  # Frame đối chứng trước đó
    reference_bbox: Optional[tuple] = None    # Bounding box của người tại thời điểm đối chứng
    reference_type: str = "COMPLIANT"
    violation_bbox: Optional[tuple] = None
    violation_confidence: Optional[float] = None
    extra: Optional[dict[str, Any]] = None


def _center(bbox):
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _center_dist(a, b):
    ca, cb = _center(a), _center(b)
    return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5


class ViolationDeduplicator:
    """Lọc event trùng — 1 instance riêng cho mỗi camera (trạng thái theo camera)."""

    def __init__(
        self,
        camera_id=DEFAULT_CAMERA_ID,
        cooldown_s=COOLDOWN_DURATION_S,
        cooldown_map: Optional[dict[str, float]] = None,
        id_switch_grace_s=ID_SWITCH_GRACE_S,
        id_switch_max_dist_ratio=ID_SWITCH_MAX_DIST_RATIO,
        camera_level_cooldown=False,
    ):
        self.camera_id = camera_id
        self.cooldown_s = float(cooldown_s)
        self.cooldown_map: dict[str, float] = (
            {normalize_rule_code(k): max(1.0, float(v)) for k, v in cooldown_map.items()}
            if cooldown_map
            else {}
        )
        self.id_switch_grace_s = float(id_switch_grace_s)
        self.id_switch_max_dist_ratio = float(id_switch_max_dist_ratio)
        self.camera_level_cooldown = bool(camera_level_cooldown)
        self._canonical: dict[int, int] = {}
        self._next_canonical = 0
        self._last_bbox: dict[int, tuple] = {}
        self._last_seen: dict[int, float] = {}
        self._recently_lost: dict[int, tuple[tuple, float]] = {}
        self._last_emit: dict[tuple[int, str], float] = {}
        self._last_camera_emit: dict[str, float] = {}
        self._prev_ids: set[int] = set()

    def get_cooldown(self, violation_type: str) -> float:
        """Lấy cooldown (giây) riêng cho loại vi phạm, fallback về cooldown_s chung."""
        norm = normalize_rule_code(violation_type)
        if norm in self.cooldown_map:
            return max(1.0, float(self.cooldown_map[norm]))
        if violation_type in self.cooldown_map:
            return max(1.0, float(self.cooldown_map[violation_type]))
        return max(1.0, float(self.cooldown_s))

    def reset_rules(self, rule_codes: Iterable[str]) -> int:
        targets = {normalize_rule_code(c) for c in rule_codes if c}
        if not targets:
            return 0
        removed = 0
        for key in list(self._last_emit.keys()):
            if normalize_rule_code(key[1]) in targets:
                del self._last_emit[key]
                removed += 1
        return removed

    def enable_camera_level_cooldown(self) -> None:
        """Giữ tương thích ngược (không khóa chéo người khác cùng camera theo D08)."""
        self.camera_level_cooldown = False

    def on_tracker_reset(self) -> None:
        """Reset ánh xạ track_id -> canonical_id khi tracker/scene reset, bảo toàn _last_emit và _next_canonical đơn điệu."""
        self._prev_ids.clear()
        self._canonical.clear()
        self._last_bbox.clear()
        self._last_seen.clear()
        self._recently_lost.clear()

    def _update_links(self, persons, t):
        current_ids = set(persons.keys())
        lost_ids = self._prev_ids - current_ids
        new_ids = current_ids - self._prev_ids

        for tid in lost_ids:
            if tid in self._canonical and tid in self._last_bbox:
                self._recently_lost[self._canonical[tid]] = (
                    self._last_bbox[tid], self._last_seen.get(tid, t))

        # hết hạn: track mất quá lâu -> không còn nghi đổi ID nữa
        for can_id in list(self._recently_lost.keys()):
            if t - self._recently_lost[can_id][1] > self.id_switch_grace_s:
                del self._recently_lost[can_id]

        for tid in new_ids:
            bbox = persons[tid]
            best = None
            best_dist = float("inf")
            best_bbox = None
            for can_id in list(self._recently_lost.keys()):
                old_bbox, lost_t = self._recently_lost[can_id]
                d = _center_dist(bbox, old_bbox)
                if d < best_dist:
                    best, best_dist, best_bbox = can_id, d, old_bbox
            if best is not None and best_bbox is not None:
                ref_h = max(bbox[3] - bbox[1], best_bbox[3] - best_bbox[1])
                h_new = bbox[3] - bbox[1]
                h_old = best_bbox[3] - best_bbox[1]
                w_new = bbox[2] - bbox[0]
                w_old = best_bbox[2] - best_bbox[0]
                aspect_new = w_new / h_new if h_new > 0 else 0
                aspect_old = w_old / h_old if h_old > 0 else 0
                aspect_diff = abs(aspect_new - aspect_old)
                h_ratio = min(h_new, h_old) / max(h_new, h_old) if ref_h > 0 else 0

                # SEC-10: Verify bounding box aspect ratio and height consistency to prevent spatial track collision
                if best_dist <= self.id_switch_max_dist_ratio * ref_h and aspect_diff < 0.20 and h_ratio > 0.70:
                    self._canonical[tid] = best
                    del self._recently_lost[best]
                    continue
            self._canonical[tid] = self._next_canonical
            self._next_canonical += 1

        for tid, bbox in persons.items():
            self._last_bbox[tid] = bbox
            self._last_seen[tid] = t
        self._prev_ids = current_ids

        # SEC-18: Evict stale tracks and emission records older than 2x max cooldown to prevent unbounded memory growth
        max_cd = max([self.cooldown_s, *self.cooldown_map.values()]) if self.cooldown_map else self.cooldown_s
        cutoff = t - (max_cd * 2.0)
        for tid in list(self._last_seen.keys()):
            if self._last_seen[tid] < cutoff:
                self._canonical.pop(tid, None)
                self._last_bbox.pop(tid, None)
                self._last_seen.pop(tid, None)

        for key in list(self._last_emit.keys()):
            if self._last_emit[key] < cutoff:
                self._last_emit.pop(key, None)

    def filter(self, confirmed_events, detections, t):
        """Lọc các event VI-06 đã xác nhận -> danh sách ViolationEvent được phát.

        Khóa chống trùng chuẩn D08: (camera_id, canonical_person_id, violation_type).
        """
        t = float(t)
        persons = {d.track_id: d.bbox for d in detections
                   if d.class_name == PERSON and d.track_id is not None}
        self._update_links(persons, t)

        out = []
        for c in confirmed_events:
            can = self._canonical.get(c.person_track_id, c.person_track_id)
            key = (can, c.violation_type)
            eff_cd = self.get_cooldown(c.violation_type)
            last = self._last_emit.get(key)
            if last is not None and t - last < eff_cd:
                continue
            self._last_emit[key] = t
            out.append(ViolationEvent(
                event_id=uuid.uuid4().hex[:12],
                camera_id=self.camera_id,
                person_track_id=c.person_track_id,
                canonical_person_id=can,
                violation_type=c.violation_type,
                start_t=c.start_t,
                confirmed_t=c.confirmed_t,
                duration_s=c.duration_s,
                reference_frame=getattr(c, "reference_frame", None),
                reference_bbox=getattr(c, "reference_bbox", None),
                reference_type=getattr(c, "reference_type", "COMPLIANT"),
                violation_bbox=getattr(c, "violation_bbox", None),
                violation_confidence=getattr(c, "violation_confidence", None),
                extra=getattr(c, "extra", None),
            ))
        return out
