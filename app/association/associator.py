"""VI-04: Ghép PPE với đúng Person bằng hình học vùng cơ thể động (head/face/torso/hands/feet/full_body).

Giữ 100% tương thích ngược cho 2 lớp lõi (Helmet / Safety Vest) theo tài liệu Phase 2:
  - Helmet: tâm mũ trong vùng ngang trung tâm (lề 15% mỗi bên) và trên 40% chiều cao.
  - Safety Vest: vùng thân (25%..85% chiều cao) kết hợp overlap IoU >= 0.10.
  - 1 PPE chỉ ghép cho tối đa 1 người (1-1 greedy); không dựa vào tổng số PPE.
  - Người có bbox cao dưới MIN_PERSON_HEIGHT_PX -> UNKNOWN.
  - SEC-15: Detection PPE không có track_id nhận sentinel -1 thay vì None.

Phase 3 mở rộng:
  - PersonPPE lưu bản đồ động `matched_items: dict[str, Optional[int]]` và `item_confidences: dict[str, float]`.
  - Hỗ trợ tham số hình học động (`BodyRegionSpec`) đọc từ `SafetyRuleCatalog.aiRuleMetadata`.
"""
from dataclasses import dataclass, field
from typing import Any, Optional

from app.config import (
    MIN_PERSON_HEIGHT_PX,
    PPE_HEAD_X_MARGIN,
    PPE_HEAD_Y_MAX,
    PPE_TORSO_Y_MIN,
    PPE_TORSO_Y_MAX,
    PPE_TORSO_IOU_MIN,
)
from app.detection.adapter import HELMET, PERSON, SAFETY_VEST

UNKNOWN = "unknown"   # người quá nhỏ / thiếu bằng chứng — không kết luận
MATCHED = "matched"


@dataclass(frozen=True)
class BodyRegionSpec:
    """Thông số hình học vùng cơ thể dùng để ghép một lớp PPE với Person."""
    region: str  # "head" | "face" | "torso" | "hands" | "feet" | "full_body"
    x_margin: float = 0.15
    y_min: float = 0.0
    y_max: float = 1.0
    iou_min: float = 0.05
    anchor_y: float = 0.50


DEFAULT_BODY_REGION_SPECS: dict[str, BodyRegionSpec] = {
    "head": BodyRegionSpec(
        region="head",
        x_margin=PPE_HEAD_X_MARGIN,
        y_min=0.0,
        y_max=PPE_HEAD_Y_MAX,
        iou_min=0.0,
        anchor_y=0.10,
    ),
    "face": BodyRegionSpec(
        region="face",
        x_margin=0.15,
        y_min=0.05,
        y_max=0.30,
        iou_min=0.05,
        anchor_y=0.17,
    ),
    "torso": BodyRegionSpec(
        region="torso",
        x_margin=0.0,
        y_min=PPE_TORSO_Y_MIN,
        y_max=PPE_TORSO_Y_MAX,
        iou_min=PPE_TORSO_IOU_MIN,
        anchor_y=0.55,
    ),
    "hands": BodyRegionSpec(
        region="hands",
        x_margin=0.25,
        y_min=0.30,
        y_max=0.85,
        iou_min=0.05,
        anchor_y=0.58,
    ),
    "feet": BodyRegionSpec(
        region="feet",
        x_margin=0.15,
        y_min=0.70,
        y_max=1.05,
        iou_min=0.05,
        anchor_y=0.92,
    ),
    "full_body": BodyRegionSpec(
        region="full_body",
        x_margin=0.0,
        y_min=0.0,
        y_max=1.0,
        iou_min=0.10,
        anchor_y=0.50,
    ),
}


def build_body_region_spec(metadata: Optional[dict[str, Any]] = None) -> BodyRegionSpec:
    """Dựng BodyRegionSpec từ `aiRuleMetadata` của SafetyRuleCatalog (có fallback an toàn)."""
    meta = metadata if isinstance(metadata, dict) else {}
    region = str(meta.get("bodyRegion", meta.get("body_region", "full_body")) or "full_body").strip().lower()
    base = DEFAULT_BODY_REGION_SPECS.get(region, DEFAULT_BODY_REGION_SPECS["full_body"])

    def _float_opt(keys: tuple[str, ...], default: float) -> float:
        for k in keys:
            val = meta.get(k)
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
        return default

    y_min = _float_opt(("yMin", "y_min"), base.y_min)
    y_max = _float_opt(("yMax", "y_max"), base.y_max)
    if y_max <= y_min:
        y_min, y_max = base.y_min, base.y_max

    return BodyRegionSpec(
        region=region,
        x_margin=max(0.0, min(0.45, _float_opt(("xMargin", "x_margin"), base.x_margin))),
        y_min=y_min,
        y_max=y_max,
        iou_min=max(0.0, min(1.0, _float_opt(("iouMin", "iou_min"), base.iou_min))),
        anchor_y=max(0.0, min(1.0, _float_opt(("anchorY", "anchor_y"), base.anchor_y))),
    )


@dataclass
class PersonPPE:
    """Kết quả ghép PPE của một người trong một frame.

    helmet_track_id/vest_track_id = None nghĩa là frame này không ghép được PPE đó.
    matched_items lưu tổng quát mọi lớp PPE động (helmet, safety_vest, safety_gloves, ...).
    """
    person_track_id: int
    person_bbox: tuple  # (x1, y1, x2, y2)
    helmet_track_id: Optional[int] = None
    vest_track_id: Optional[int] = None
    status: str = MATCHED  # MATCHED | UNKNOWN
    matched_items: dict[str, Optional[int]] = field(default_factory=dict)
    item_confidences: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.helmet_track_id is not None and HELMET not in self.matched_items:
            self.matched_items[HELMET] = self.helmet_track_id
        elif self.helmet_track_id is None and self.matched_items.get(HELMET) is not None:
            self.helmet_track_id = self.matched_items[HELMET]

        if self.vest_track_id is not None and SAFETY_VEST not in self.matched_items:
            self.matched_items[SAFETY_VEST] = self.vest_track_id
        elif self.vest_track_id is None and self.matched_items.get(SAFETY_VEST) is not None:
            self.vest_track_id = self.matched_items[SAFETY_VEST]

    def get_item_track_id(self, class_name: str) -> Optional[int]:
        key = str(class_name or "").strip().lower()
        if key in self.matched_items:
            return self.matched_items[key]
        if key == HELMET:
            return self.helmet_track_id
        if key == SAFETY_VEST:
            return self.vest_track_id
        return None

    def has_item(self, class_name: str) -> bool:
        return self.get_item_track_id(class_name) is not None


def _center(bbox):
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area = lambda r: max(0.0, (r[2] - r[0])) * max(0.0, (r[3] - r[1]))
    denom = area(a) + area(b) - inter
    return (inter / denom) if denom > 0 else 0.0


def _helmet_candidates(person_bbox, helmets):
    """Các mũ thỏa điều kiện vùng đầu của người; trả (điểm gần mỏ neo đầu, mũ)."""
    x1, y1, x2, y2 = person_bbox
    w, h = x2 - x1, y2 - y1
    anchor_x, anchor_y = (x1 + x2) / 2.0, y1 + 0.10 * h  # vị trí đầu dự kiến
    out = []
    for hm in helmets:
        hx, hy = _center(hm.bbox)
        if x1 + PPE_HEAD_X_MARGIN * w <= hx <= x2 - PPE_HEAD_X_MARGIN * w \
                and hy < y1 + PPE_HEAD_Y_MAX * h:
            dist = ((hx - anchor_x) ** 2 + (hy - anchor_y) ** 2) ** 0.5
            out.append((dist, hm))
    return out


def _vest_candidates(person_bbox, vests):
    """Các áo thỏa điều kiện vùng thân (tâm trong dải thân HOẶC overlap đủ lớn)."""
    x1, y1, x2, y2 = person_bbox
    h = y2 - y1
    torso = (x1, y1 + PPE_TORSO_Y_MIN * h, x2, y1 + PPE_TORSO_Y_MAX * h)
    cx, cy = (x1 + x2) / 2.0, y1 + 0.55 * h  # tâm vùng thân dự kiến
    out = []
    for vt in vests:
        vx, vy = _center(vt.bbox)
        in_torso = torso[0] <= vx <= torso[2] and torso[1] <= vy <= torso[3]
        iou = _iou(vt.bbox, torso)
        if in_torso or iou >= PPE_TORSO_IOU_MIN:
            dist = ((vx - cx) ** 2 + (vy - cy) ** 2) ** 0.5
            out.append(((-iou, dist), vt))  # ưu tiên overlap lớn trước, rồi gần nhất
    return out


def _region_candidates(person_bbox, items, spec: BodyRegionSpec):
    """Ghép tổng quát theo BodyRegionSpec cho mọi loại PPE (đầu/mặt/thân/tay/chân/toàn thân)."""
    x1, y1, x2, y2 = person_bbox
    w, h = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))

    if spec.region == "hands":
        # Tay có thể vươn ngang ra biên ngoài bbox người -> nới rộng ngang theo x_margin
        rx1 = x1 - spec.x_margin * w
        rx2 = x2 + spec.x_margin * w
    else:
        inset = min(spec.x_margin, 0.45) * w
        rx1 = x1 + inset
        rx2 = x2 - inset
        if rx2 <= rx1:
            rx1, rx2 = x1, x2

    ry1 = y1 + spec.y_min * h
    ry2 = y1 + spec.y_max * h
    region_box = (rx1, ry1, rx2, ry2)
    anchor_x = (x1 + x2) / 2.0
    anchor_y = y1 + spec.anchor_y * h

    out = []
    for item in items:
        cx, cy = _center(item.bbox)
        in_region = rx1 <= cx <= rx2 and ry1 <= cy <= ry2
        iou = _iou(item.bbox, region_box)
        iou_ok = spec.iou_min > 0.0 and iou >= spec.iou_min
        if in_region or iou_ok:
            dist = ((cx - anchor_x) ** 2 + (cy - anchor_y) ** 2) ** 0.5
            out.append(((-iou, dist), item))
    return out


def _assign_with_conf(person_bboxes, candidates_fn, ppe_list):
    """Ghép 1-1 tham lam theo độ phù hợp: mỗi PPE tối đa 1 người, trả kèm confidence."""
    pairs = []
    for person_idx, person_bbox in enumerate(person_bboxes):
        for score, ppe in candidates_fn(person_bbox, ppe_list):
            pairs.append((score, person_idx, ppe))
    pairs.sort(key=lambda t: t[0])

    assigned_tid: dict[int, int] = {}
    assigned_conf: dict[int, float] = {}
    used_ppe: set[int] = set()
    for _, person_idx, ppe in pairs:
        ppe_id = id(ppe)
        if person_idx in assigned_tid or ppe_id in used_ppe:
            continue
        # SEC-15: If ppe.track_id is None (untracked secondary detection in YOLO),
        # assign sentinel -1 instead of None to prevent false positive missing PPE violations
        assigned_tid[person_idx] = ppe.track_id if ppe.track_id is not None else -1
        assigned_conf[person_idx] = float(getattr(ppe, "confidence", 0.0))
        used_ppe.add(ppe_id)
    return assigned_tid, assigned_conf


def _assign(person_bboxes, candidates_fn, ppe_list):
    """Ghép 1-1 tham lam theo độ phù hợp (giữ nguyên signature tương thích ngược)."""
    assigned_tid, _ = _assign_with_conf(person_bboxes, candidates_fn, ppe_list)
    return assigned_tid


def associate(
    detections,
    min_height=MIN_PERSON_HEIGHT_PX,
    ppe_specs: Optional[dict[str, BodyRegionSpec]] = None,
):
    """Ghép PPE cho từng người trong 1 frame -> list[PersonPPE].

    Chỉ ghép cho Person có track_id (theo dõi được); PPE không khớp ai thì bỏ qua.
    Khi `ppe_specs` được truyền vào, ghép động tất cả các lớp PPE được khai báo.
    """
    persons = [d for d in detections if d.class_name == PERSON and d.track_id is not None]
    if not persons:
        return []

    ok_idx = [i for i, p in enumerate(persons)
              if (p.bbox[3] - p.bbox[1]) >= min_height]
    ok_bboxes = [persons[i].bbox for i in ok_idx]

    # Luôn giữ đường ghép chuẩn cho helmet & safety_vest (tương thích 100% test cũ)
    per_class_tid: dict[str, dict[int, int]] = {}
    per_class_conf: dict[str, dict[int, float]] = {}

    specs_to_run: dict[str, Optional[BodyRegionSpec]] = {}
    if ppe_specs:
        for cls_name, spec in ppe_specs.items():
            key = str(cls_name or "").strip().lower()
            if key and key != PERSON:
                specs_to_run[key] = spec
    else:
        specs_to_run[HELMET] = None
        specs_to_run[SAFETY_VEST] = None

    # Đảm bảo helmet & safety_vest luôn có mặt nếu có detection tương ứng
    for core_cls in (HELMET, SAFETY_VEST):
        if core_cls not in specs_to_run and any(d.class_name == core_cls for d in detections):
            specs_to_run[core_cls] = None

    def _make_region_cand_fn(sp: BodyRegionSpec):
        def _fn(pb, its):
            return _region_candidates(pb, its, sp)
        return _fn

    for cls_name, spec_opt in specs_to_run.items():
        items = [d for d in detections if d.class_name == cls_name]
        if not items or not ok_bboxes:
            per_class_tid[cls_name] = {}
            per_class_conf[cls_name] = {}
            continue

        if cls_name == HELMET and (spec_opt is None or spec_opt == DEFAULT_BODY_REGION_SPECS["head"]):
            cand_fn = _helmet_candidates
        elif cls_name == SAFETY_VEST and (spec_opt is None or spec_opt == DEFAULT_BODY_REGION_SPECS["torso"]):
            cand_fn = _vest_candidates
        else:
            effective_spec = spec_opt if spec_opt is not None else DEFAULT_BODY_REGION_SPECS["full_body"]
            cand_fn = _make_region_cand_fn(effective_spec)

        raw_tids, raw_confs = _assign_with_conf(ok_bboxes, cand_fn, items)
        per_class_tid[cls_name] = {ok_idx[j]: tid for j, tid in raw_tids.items()}
        per_class_conf[cls_name] = {ok_idx[j]: c for j, c in raw_confs.items()}

    helmet_map = per_class_tid.get(HELMET, {})
    vest_map = per_class_tid.get(SAFETY_VEST, {})

    results = []
    for i, p in enumerate(persons):
        if i not in ok_idx:
            results.append(PersonPPE(p.track_id, p.bbox, status=UNKNOWN))
        else:
            matched_items: dict[str, Optional[int]] = {}
            item_confidences: dict[str, float] = {}
            for cls_name, tid_map in per_class_tid.items():
                tid_val = tid_map.get(i)
                matched_items[cls_name] = tid_val
                if tid_val is not None:
                    item_confidences[cls_name] = per_class_conf.get(cls_name, {}).get(i, 0.0)
            results.append(PersonPPE(
                person_track_id=p.track_id,
                person_bbox=p.bbox,
                helmet_track_id=helmet_map.get(i),
                vest_track_id=vest_map.get(i),
                matched_items=matched_items,
                item_confidences=item_confidences,
            ))
    return results
