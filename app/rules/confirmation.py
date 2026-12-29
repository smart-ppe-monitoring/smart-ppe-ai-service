"""VI-06: Xác nhận vi phạm theo thời gian — dùng timestamp, không dựa cứng vào số frame.

Phase 3 nâng cấp:
  - Hỗ trợ `duration_map` và `grace_period_map` cho MỌI mã quy tắc động (`NO_GLOVES`,
    `FIRE_SMOKE`, `PEOPLE_COUNT_LIMIT`, `FALL_DETECTED`, ...), đồng thời giữ nguyên
    tương thích alias chữ thường (`no_safety_vest`, `no_helmet`).
  - Bổ sung `reset_rules(rule_codes)` cho Hot-Reload có chọn lọc: chỉ xóa streak của
    đúng các mã quy tắc có thay đổi, bảo toàn tuyệt đối streak của quy tắc khác và
    bộ đệm ảnh đối chứng `_compliant_frames`.
  - Mang theo `violation_bbox`, `violation_confidence`, `extra` cho sự kiện vùng/khói lửa.
"""
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from app.config import (
    CONFIRMATION_DURATION_S,
    CONFIRMATION_DURATION_HELMET_S,
    CONFIRMATION_DURATION_VEST_S,
    CONFIRMATION_DURATION_MAP,
    COMPLIANT_GRACE_PERIOD_S,
)
from app.constants import (
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
)
from app.rules.catalog import normalize_rule_code
from app.rules.safety import COMPLIANT, UNKNOWN, VIOLATION_CANDIDATE


@dataclass
class ConfirmedViolation:
    """Sự kiện vi phạm đã được xác nhận đủ thời lượng."""
    person_track_id: int
    violation_type: str  # "NO_HELMET" | "NO_VEST" | "NO_GLOVES" | "FIRE_SMOKE" | ...
    start_t: float       # thời điểm bắt đầu chuỗi vi phạm (giây)
    confirmed_t: float   # thời điểm xác nhận (giây)
    duration_s: float    # tổng thời gian CANDIDATE trong chuỗi
    reference_frame: object = None  # Ảnh đối chứng chụp trước đó (tuân thủ hoặc t=0s)
    reference_bbox: Optional[tuple] = None    # Bounding box của người tại thời điểm chụp đối chứng (x1, y1, x2, y2)
    reference_type: str = "COMPLIANT"  # "COMPLIANT" | "START"
    violation_bbox: Optional[tuple] = None
    violation_confidence: Optional[float] = None
    extra: Optional[dict[str, Any]] = None


class ViolationConfirmation:
    """Bộ xác nhận theo thời gian — 1 instance riêng cho mỗi camera/nguồn video."""

    def __init__(
        self,
        duration_s=CONFIRMATION_DURATION_S,
        duration_map=None,
        grace_period_s=COMPLIANT_GRACE_PERIOD_S,
        grace_period_map: Optional[dict[str, float]] = None,
        max_gap_s=2.0,
        max_compliant_frames=50,
    ):
        self.duration_s = float(duration_s)
        self.grace_period_s = float(grace_period_s)
        self.grace_period_map: dict[str, float] = (
            {self._normalize_code(k): max(0.0, float(v)) for k, v in grace_period_map.items()}
            if grace_period_map
            else {}
        )
        # Nếu duration_map được truyền vào tường minh: sử dụng nó
        # Nếu không truyền:
        # - Nếu duration_s khác DEFAULT (ví dụ test truyền ViolationConfirmation(3.0)): dùng duration_s cho tất cả loại vi phạm
        # - Nếu duration_s là mặc định: sử dụng CONFIRMATION_DURATION_MAP ({NO_HELMET: 2.0s, NO_VEST: 4.0s})
        if duration_map is not None:
            self.duration_map = dict(duration_map)
        elif self.duration_s != float(CONFIRMATION_DURATION_S):
            self.duration_map = {
                VIOLATION_NO_HELMET: self.duration_s,
                VIOLATION_NO_VEST: self.duration_s,
            }
        else:
            self.duration_map = dict(CONFIRMATION_DURATION_MAP)

        # SEC-16: Cap maximum allowable frame interval delta to prevent instant violation on stream reconnect
        self.max_gap_s = float(max_gap_s)
        # SEC-26: Bound maximum cached compliant frames to prevent memory exhaustion (CWE-400)
        self.max_compliant_frames = int(max_compliant_frames)
        # (person, violation_type) -> (start_t, acc, prev_t, was_candidate)
        self._streaks: dict[tuple[int, str], tuple[float, float, float, bool]] = {}
        self._emitted: set[tuple[int, str]] = set()
        # Bộ đệm ảnh đối chứng: lưu (frame, bbox) hợp lệ gần nhất hoặc frame bắt đầu vi phạm
        self._compliant_frames: dict[int, tuple[Any, Optional[tuple]]] = {}
        self._start_frames: dict[tuple[int, str], tuple[Any, Optional[tuple]]] = {}
        self._last_compliant_t: dict[int, float] = {}

    @staticmethod
    def _normalize_code(violation_type: str) -> str:
        vt_raw = str(violation_type or "").strip().upper()
        if vt_raw in ("NO_SAFETY_VEST", "NO_VEST", "SAFETY_VEST"):
            return VIOLATION_NO_VEST
        if vt_raw in ("NO_HELMET", "NO_HARDHAT", "NO_HARD_HAT"):
            return VIOLATION_NO_HELMET
        return normalize_rule_code(vt_raw)

    def get_duration(self, violation_type: str) -> float:
        """Lấy ngưỡng thời gian xác nhận (giây) theo loại vi phạm (hỗ trợ mọi mã động)."""
        vt_norm = self._normalize_code(violation_type)
        val = self.duration_map.get(violation_type)
        if val is None:
            val = self.duration_map.get(vt_norm)
        if val is None:
            # Kiểm tra khóa viết hoa khác trong duration_map
            for k, v in self.duration_map.items():
                if self._normalize_code(k) == vt_norm:
                    val = v
                    break
        if val is None:
            if vt_norm == VIOLATION_NO_VEST:
                val = CONFIRMATION_DURATION_VEST_S
            elif vt_norm == VIOLATION_NO_HELMET:
                val = CONFIRMATION_DURATION_HELMET_S
            else:
                val = self.duration_s
        try:
            return max(0.5, float(val))
        except (TypeError, ValueError):
            return 2.0

    def get_grace_period(self, violation_type: str) -> float:
        """Lấy grace period (giây) theo từng quy tắc, fallback về grace_period_s chung."""
        vt_norm = self._normalize_code(violation_type)
        if vt_norm in self.grace_period_map:
            return max(0.0, float(self.grace_period_map[vt_norm]))
        if violation_type in self.grace_period_map:
            return max(0.0, float(self.grace_period_map[violation_type]))
        return max(0.0, float(self.grace_period_s))

    def reset_rules(self, rule_codes: Iterable[str]) -> int:
        """Reset có chọn lọc CHỈ các streak thuộc đúng danh sách `rule_codes` bị thay đổi.

        Không xóa streak của các quy tắc khác và giữ nguyên `_compliant_frames` / `_last_compliant_t`.
        Trả về số lượng streak đã được reset.
        """
        targets = {self._normalize_code(c) for c in rule_codes if c}
        if not targets:
            return 0
        removed = 0
        for key in list(self._streaks.keys()):
            if self._normalize_code(key[1]) in targets:
                del self._streaks[key]
                self._emitted.discard(key)
                self._start_frames.pop(key, None)
                removed += 1
        for key in list(self._emitted):
            if self._normalize_code(key[1]) in targets:
                self._emitted.discard(key)
        for key in list(self._start_frames.keys()):
            if self._normalize_code(key[1]) in targets:
                self._start_frames.pop(key, None)
        return removed

    def update(self, t, person_states, frame=None, detections=None):
        """Nhận trạng thái VI-05 của một frame tại thời điểm t (giây).

        Trả danh sách ConfirmedViolation mới được xác nhận trong frame này.
        """
        t = float(t)
        present = {}      # person_track_id -> PersonState
        candidates = set()  # (person, violation_type) đang là CANDIDATE frame này

        # Trích xuất tọa độ bbox của từng person trong frame hiện tại
        person_bboxes = {}
        if detections is not None:
            for d in detections:
                if getattr(d, "class_name", "") == "person" and getattr(d, "track_id", None) is not None:
                    person_bboxes[d.track_id] = tuple(d.bbox) if hasattr(d, "bbox") else None

        for s in person_states:
            present[s.person_track_id] = s
            if s.status == COMPLIANT:
                self._last_compliant_t[s.person_track_id] = t
                if frame is not None:
                    self._compliant_frames[s.person_track_id] = (frame.copy(), person_bboxes.get(s.person_track_id))
            elif s.status == VIOLATION_CANDIDATE:
                for vt in s.violations:
                    candidates.add((s.person_track_id, vt))

        # SEC-26: Dọn dẹp chủ động toàn bộ compliant_frames của các track không còn trong present
        active_pids = set(present.keys())
        for pid in list(self._compliant_frames.keys()):
            if pid not in active_pids:
                self._compliant_frames.pop(pid, None)

        for pid in list(self._last_compliant_t.keys()):
            if pid not in active_pids:
                self._last_compliant_t.pop(pid, None)

        if len(self._compliant_frames) > self.max_compliant_frames:
            overflow = len(self._compliant_frames) - self.max_compliant_frames
            for k in list(self._compliant_frames.keys())[:overflow]:
                self._compliant_frames.pop(k, None)

        confirmed = []

        for key in list(self._streaks.keys()):
            pid, vt = key
            start_t, acc, prev_t, was_cand = self._streaks[key]

            if pid not in present:
                del self._streaks[key]
                self._emitted.discard(key)
                self._compliant_frames.pop(pid, None)
                self._start_frames.pop(key, None)
                self._last_compliant_t.pop(pid, None)
                continue

            s = present[pid]
            if key in candidates:
                if was_cand:
                    # SEC-16: Validate time delta, ignore backward timestamps and reset on network gap
                    dt = t - prev_t
                    if dt <= 0:
                        dt = 0.0
                    elif dt > self.max_gap_s:
                        acc = 0.0
                        start_t = t
                        dt = 0.0
                    acc += dt
                self._streaks[key] = (start_t, acc, t, True)
                req_duration = self.get_duration(vt)
                if key not in self._emitted and acc >= req_duration:
                    self._emitted.add(key)
                    ref_data = self._compliant_frames.get(pid)
                    ref_type = "COMPLIANT"
                    if ref_data is None:
                        ref_data = self._start_frames.get(key)
                        ref_type = "START"

                    ref_frame = None
                    ref_bbox = None
                    if isinstance(ref_data, tuple):
                        ref_frame, ref_bbox = ref_data
                    else:
                        ref_frame = ref_data

                    self._start_frames.pop(key, None)

                    details_map = getattr(s, "violation_details", None) or {}
                    detail_obj = details_map.get(vt)
                    v_bbox = getattr(detail_obj, "bbox", None) if detail_obj is not None else None
                    v_conf = getattr(detail_obj, "confidence", None) if detail_obj is not None else None
                    v_extra = getattr(detail_obj, "extra", None) if detail_obj is not None else None

                    confirmed.append(ConfirmedViolation(
                        person_track_id=pid,
                        violation_type=vt,
                        start_t=round(start_t, 3),
                        confirmed_t=round(t, 3),
                        duration_s=round(acc, 3),
                        reference_frame=ref_frame,
                        reference_bbox=ref_bbox,
                        reference_type=ref_type,
                        violation_bbox=v_bbox,
                        violation_confidence=v_conf,
                        extra=dict(v_extra) if isinstance(v_extra, dict) else None,
                    ))
            elif s.status == COMPLIANT or s.status == VIOLATION_CANDIDATE:
                del self._streaks[key]
                self._emitted.discard(key)
                self._start_frames.pop(key, None)
            else:
                self._streaks[key] = (start_t, acc, t, False)

        for key in candidates:
            if key not in self._streaks:
                pid, vt = key
                last_comp = self._last_compliant_t.get(pid)
                grace = self.get_grace_period(vt)
                if grace > 0 and last_comp is not None and (t - last_comp) < grace:
                    continue
                self._streaks[key] = (t, 0.0, t, True)
                if frame is not None:
                    s_obj = present.get(pid)
                    details_map = getattr(s_obj, "violation_details", None) or {}
                    detail_obj = details_map.get(vt)
                    start_bbox = person_bboxes.get(pid) or (
                        getattr(detail_obj, "bbox", None) if detail_obj is not None else None
                    )
                    self._start_frames[key] = (frame.copy(), start_bbox)

        return confirmed

    def reset(self):
        """Reset toàn bộ chuỗi theo dõi và bộ đệm (dùng khi luồng ngắt quãng hoặc chuyển cảnh)."""
        self._streaks.clear()
        self._emitted.clear()
        self._compliant_frames.clear()
        self._start_frames.clear()
        self._last_compliant_t.clear()
