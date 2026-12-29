"""Đánh giá lịch ca làm việc (RuleSchedule) theo múi giờ IANA.

Quy ước đồng bộ với smart-ppe-site-service (@smart-ppe/common):
- daysOfWeek: mảng số nguyên 0 (Chủ Nhật) .. 6 (Thứ Bảy) (quy ước JavaScript Date.getDay()).
- startTime / endTime: chuỗi "HH:mm" (24h).
- Hỗ trợ cả ca trong ngày (VD: 06:00 -> 22:00) lẫn ca qua đêm (VD: 22:00 -> 06:00).
- Nếu danh sách schedules rỗng -> quy tắc luôn có hiệu lực 24/7.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

_ZoneInfo: Any
try:
    from zoneinfo import ZoneInfo as _ZoneInfo
except ImportError:  # pragma: no cover
    _ZoneInfo = None

DEFAULT_TIMEZONE = "Asia/Ho_Chi_Minh"
_VN_FIXED_TZ = timezone(timedelta(hours=7))


@dataclass(frozen=True)
class RuleSchedule:
    days_of_week: tuple[int, ...] = field(default_factory=tuple)
    start_time: str = "00:00"
    end_time: str = "23:59"
    timezone_name: str = DEFAULT_TIMEZONE

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional["RuleSchedule"]:
        if not isinstance(raw, dict):
            return None
        days_raw = raw.get("daysOfWeek", raw.get("days_of_week"))
        days: list[int] = []
        if isinstance(days_raw, (list, tuple)):
            for d in days_raw:
                try:
                    di = int(d)
                except (TypeError, ValueError):
                    continue
                if 0 <= di <= 6 and di not in days:
                    days.append(di)
        start_str = str(raw.get("startTime", raw.get("start_time", "")) or "").strip()
        end_str = str(raw.get("endTime", raw.get("end_time", "")) or "").strip()
        if not _parse_hhmm(start_str) or not _parse_hhmm(end_str):
            return None
        tz_name = str(raw.get("timezone", raw.get("timezone_name", DEFAULT_TIMEZONE)) or DEFAULT_TIMEZONE).strip()
        return cls(
            days_of_week=tuple(sorted(days)),
            start_time=start_str,
            end_time=end_str,
            timezone_name=tz_name or DEFAULT_TIMEZONE,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "daysOfWeek": list(self.days_of_week),
            "startTime": self.start_time,
            "endTime": self.end_time,
            "timezone": self.timezone_name,
        }


def _parse_hhmm(raw: str) -> Optional[int]:
    if not raw or ":" not in raw:
        return None
    parts = raw.split(":", 1)
    try:
        hh = int(parts[0])
        mm = int(parts[1])
    except (TypeError, ValueError):
        return None
    if hh == 24 and mm == 0:
        return 24 * 60
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return hh * 60 + mm
    return None


def _resolve_tz(tz_name: str):
    cleaned = (tz_name or DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    if _ZoneInfo is not None:
        try:
            return _ZoneInfo(cleaned)
        except Exception:
            pass
    if cleaned in ("Asia/Ho_Chi_Minh", "Asia/Saigon", "UTC+7", "+07:00"):
        return _VN_FIXED_TZ
    if cleaned.upper() in ("UTC", "ETC/UTC", "Z"):
        return timezone.utc
    return _VN_FIXED_TZ


def _js_weekday(dt: datetime) -> int:
    """Chuyển đổi Python weekday (0=Mon..6=Sun) -> JS getDay (0=Sun..6=Sat)."""
    return (dt.weekday() + 1) % 7


def is_schedule_item_active(
    schedule: RuleSchedule,
    now_utc: Optional[datetime] = None,
) -> bool:
    start_min = _parse_hhmm(schedule.start_time)
    end_min = _parse_hhmm(schedule.end_time)
    if start_min is None or end_min is None:
        return True

    ref = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    local_dt = ref.astimezone(_resolve_tz(schedule.timezone_name))
    now_min = local_dt.hour * 60 + local_dt.minute
    today_js = _js_weekday(local_dt)
    days = set(schedule.days_of_week)

    if start_min == end_min:
        # Cả ngày (VD 00:00 -> 00:00)
        return (not days) or (today_js in days)

    if start_min < end_min:
        # Ca trong cùng một ngày (VD 06:00 -> 22:00)
        if days and today_js not in days:
            return False
        return start_min <= now_min < end_min

    # Ca qua đêm (VD 22:00 -> 06:00):
    # - Từ start_min..23:59: kiểm tra ngày hôm nay
    # - Từ 00:00..end_min: kiểm tra ngày hôm qua (ca bắt đầu từ hôm qua)
    if now_min >= start_min:
        return (not days) or (today_js in days)
    if now_min < end_min:
        prev_day_js = (today_js - 1) % 7
        return (not days) or (prev_day_js in days)
    return False


def is_rule_active_at(
    schedules: Optional[Sequence[RuleSchedule]],
    now_utc: Optional[datetime] = None,
) -> bool:
    """Trả về True nếu quy tắc đang trong khung giờ hiệu lực (rỗng = hoạt động 24/7)."""
    if not schedules:
        return True
    return any(is_schedule_item_active(item, now_utc=now_utc) for item in schedules)
