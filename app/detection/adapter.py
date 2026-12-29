"""VI-02: Chuẩn hóa output của detector về định dạng chung của project.

Mọi model YOLO đều được đưa về Detection(class_name, confidence, bbox x1y1x2y2)
thông qua ánh xạ TÊN lớp — pipeline không phụ thuộc ID số của từng model,
hỗ trợ cả 3 lớp lõi lẫn danh sách lớp động nạp từ SafetyRuleCatalog & ModelCapability.
"""
from dataclasses import dataclass, field
import threading
from typing import Any, Optional

PERSON = "person"
HELMET = "helmet"
SAFETY_VEST = "safety_vest"
CANONICAL_CLASSES = (PERSON, HELMET, SAFETY_VEST)

# Tên lớp của model (đã chuẩn hóa: thường, bỏ dấu gạch) -> tên chuẩn project
LABEL_ALIASES = {
    "person": PERSON,
    "helmet": HELMET,
    "hardhat": HELMET,
    "safetyvest": SAFETY_VEST,
    "vest": SAFETY_VEST,
}

_DYNAMIC_ALIASES_LOCK = threading.RLock()
_DYNAMIC_LABEL_ALIASES: dict[str, str] = {}


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: tuple  # (x1, y1, x2, y2) pixel, gốc trên-trái
    track_id: Optional[int] = None  # None khi không chạy tracking hoặc đối tượng chưa được gán ID
    extra: dict[str, Any] = field(default_factory=dict)


def _norm(name: str) -> str:
    return str(name).strip().lower().replace("-", "").replace("_", "").replace(" ", "")


def set_dynamic_label_aliases(alias_map: dict[str, str]) -> None:
    """Cập nhật bảng ánh xạ lớp động từ SafetyRuleCatalog / ModelCapability (thread-safe)."""
    normalized: dict[str, str] = {}
    for raw_key, target_cls in (alias_map or {}).items():
        k = _norm(raw_key)
        v = str(target_cls or "").strip().lower()
        if k and v:
            normalized[k] = v
    with _DYNAMIC_ALIASES_LOCK:
        _DYNAMIC_LABEL_ALIASES.clear()
        _DYNAMIC_LABEL_ALIASES.update(normalized)


def reset_dynamic_label_aliases() -> None:
    """Xóa toàn bộ bảng ánh xạ lớp động, quay về 3 lớp mặc định."""
    with _DYNAMIC_ALIASES_LOCK:
        _DYNAMIC_LABEL_ALIASES.clear()


def get_dynamic_label_aliases() -> dict[str, str]:
    with _DYNAMIC_ALIASES_LOCK:
        return dict(_DYNAMIC_LABEL_ALIASES)


def map_class_name(
    model_name: str,
    extra_aliases: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Tên lớp từ model -> tên chuẩn project; None nếu ngoài tập lớp đang quan tâm."""
    key = _norm(model_name)
    if not key:
        return None
    if extra_aliases:
        mapped = extra_aliases.get(key)
        if mapped:
            return mapped
    with _DYNAMIC_ALIASES_LOCK:
        dyn = _DYNAMIC_LABEL_ALIASES.get(key)
    if dyn:
        return dyn
    return LABEL_ALIASES.get(key)


def normalize_results(
    results,
    frame_w: int,
    frame_h: int,
    extra_aliases: Optional[dict[str, str]] = None,
):
    """Chuyển ultralytics Results (1 frame) -> list[Detection].

    Bbox được đổi từ (x1,y1,x2,y2) float sang số nguyên và cắt về trong ảnh.
    """
    detections: list[Detection] = []
    names = getattr(results, "names", None) or {}
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    track_ids = getattr(boxes, "id", None)
    for i, (xyxy, conf, cls) in enumerate(zip(boxes.xyxy, boxes.conf, boxes.cls)):
        name = map_class_name(names.get(int(cls), ""), extra_aliases=extra_aliases)
        if name is None:
            continue
        x1 = max(0.0, min(float(xyxy[0]), frame_w))
        y1 = max(0.0, min(float(xyxy[1]), frame_h))
        x2 = max(0.0, min(float(xyxy[2]), frame_w))
        y2 = max(0.0, min(float(xyxy[3]), frame_h))
        bbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))

        track_id = None
        if track_ids is not None and i < len(track_ids):
            tid = track_ids[i]
            if tid is not None and int(tid) >= 0:
                track_id = int(tid)

        detections.append(Detection(class_name=name, confidence=float(conf),
                                    bbox=bbox, track_id=track_id))
    return detections


def filter_detections_by_confidence(
    detections: list[Detection],
    default_conf: float,
    class_conf_map: Optional[dict[str, float]] = None,
    person_conf: Optional[float] = None,
) -> list[Detection]:
    """Lọc danh sách Detection theo ngưỡng tin cậy riêng cho từng lớp đối tượng.

    Ưu tiên:
      1. class_conf_map[d.class_name] nếu được cấu hình
      2. person_conf nếu d.class_name == PERSON
      3. default_conf cho các lớp PPE còn lại
    """
    out: list[Detection] = []
    for d in detections:
        extra = getattr(d, "extra", None)
        if class_conf_map and d.class_name in class_conf_map:
            min_c = float(class_conf_map[d.class_name])
        elif isinstance(extra, dict) and extra.get("aux_min_conf") is not None:
            min_c = float(extra["aux_min_conf"])
        elif d.class_name == PERSON and person_conf is not None:
            min_c = float(person_conf)
        else:
            min_c = float(default_conf)
        if d.confidence >= min_c:
            out.append(d)
    return out
