"""Phase 4: Multi-Model Inference Pipeline.

Cho phép chạy đồng thời model chính (PPE / person) và 0..N model phụ (YOLO-Pose, Hazard...)
trên CÙNG một numpy frame đã giải mã (không decode lại video):
- Model phụ dùng chung `shared_model_registry` (tiết kiệm VRAM, bảo vệ bằng infer_lock).
- Model phụ `task="pose"` làm giàu `Detection.extra["pose"]` trên `person` của model chính
  theo IoU >= 0.25 mà TUYỆT ĐỐI KHÔNG nhân bản thêm `person` vào danh sách detections.
- Các detection không phải `person` từ model phụ (VD: `fire`, `smoke`) được lọc theo ngưỡng
  `spec.conf` / `rule.min_confidence` riêng (không bị rơi bởi `default_conf` PPE) và hỗ trợ
  `track_id` offset không va chạm với `person` track IDs của model chính.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from app import config
from app.detection.adapter import Detection, PERSON, map_class_name, normalize_results
from app.detection.detector import Detector
from app.detection.model_registry import SharedModelEntry, normalize_model_path, shared_model_registry
from app.detection.tracker import PerCameraByteTracker
from app.rules.catalog import EffectiveRuleConfig

logger = logging.getLogger("multi_model")

POSE_PERSON_IOU_THRESHOLD = 0.25
AUX_TRACK_ID_STRIDE = 1_000_000


def _norm_alias_key(name: str) -> str:
    return str(name).strip().lower().replace("-", "").replace("_", "").replace(" ", "")


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return (inter / denom) if denom > 0.0 else 0.0


def _to_numpy(val: Any) -> Optional[np.ndarray]:
    if val is None:
        return None
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    try:
        return np.asarray(val, dtype=np.float32)
    except Exception:
        return None


def summarize_pose_keypoints(
    xy: Sequence[Sequence[float]],
    confs: Optional[Sequence[float]] = None,
    *,
    min_kp_conf: float = 0.30,
    horizontal_angle_deg: float = 55.0,
) -> dict[str, Any]:
    """Tính góc thân (torso_angle_deg: 0° thẳng đứng, 90° nằm ngang) từ COCO-17 keypoints."""
    pts = [(float(p[0]), float(p[1])) for p in xy]
    kp_confs = (
        [float(c) for c in confs]
        if confs is not None
        else [1.0] * len(pts)
    )

    def _avg_pair(idx_a: int, idx_b: int) -> Optional[tuple[float, float]]:
        valid = []
        for idx in (idx_a, idx_b):
            if idx < len(pts) and idx < len(kp_confs):
                x, y = pts[idx]
                c = kp_confs[idx]
                if c >= min_kp_conf and (x > 0.0 or y > 0.0):
                    valid.append((x, y))
        if not valid:
            return None
        return (
            sum(p[0] for p in valid) / len(valid),
            sum(p[1] for p in valid) / len(valid),
        )

    mid_shoulder = _avg_pair(5, 6)
    mid_hip = _avg_pair(11, 12)
    torso_angle_deg: Optional[float] = None
    is_horizontal = False
    if mid_shoulder is not None and mid_hip is not None:
        dx = abs(mid_shoulder[0] - mid_hip[0])
        dy = abs(mid_hip[1] - mid_shoulder[1])
        torso_angle_deg = round(math.degrees(math.atan2(dx, max(1e-6, dy))), 2)
        is_horizontal = torso_angle_deg >= float(horizontal_angle_deg)

    return {
        "keypoints_xy": [[round(p[0], 1), round(p[1], 1)] for p in pts],
        "keypoints_conf": [round(c, 3) for c in kp_confs],
        "torso_angle_deg": torso_angle_deg,
        "is_horizontal": is_horizontal,
    }


@dataclass
class AuxiliaryModelSpec:
    model_path: str
    task: str = "detect"
    model_id: Optional[str] = None
    conf: Optional[float] = None
    imgsz: Optional[int] = None
    class_aliases: Optional[dict[str, str]] = None
    track: bool = False

    def __post_init__(self) -> None:
        self.model_path = str(self.model_path or "").strip()
        self.task = str(self.task or "detect").strip().lower() or "detect"
        if self.conf is not None:
            self.conf = max(0.05, min(1.0, float(self.conf)))
        if self.imgsz is not None:
            self.imgsz = max(64, int(self.imgsz))
        if self.class_aliases:
            self.class_aliases = {
                str(k): str(v).strip().lower()
                for k, v in self.class_aliases.items()
                if str(k).strip() and str(v).strip()
            }


def _resolve_aux_model_path(
    raw_path: str,
    *,
    models_dir: Optional[Path],
    strict: bool,
) -> Optional[str]:
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        if strict:
            raise ValueError("Đường dẫn auxiliary model không được để trống")
        return None

    norm = cleaned.replace("\\", "/")
    if ".." in norm or "://" in norm:
        if strict:
            raise ValueError(f"Đường dẫn auxiliary model không hợp lệ: {cleaned}")
        return None

    if models_dir is None:
        return cleaned

    base_dir = models_dir.resolve()
    if norm.startswith("models/"):
        norm = norm[len("models/"):]
    if not norm:
        if strict:
            raise ValueError(f"Đường dẫn auxiliary model không hợp lệ: {cleaned}")
        return None
    try:
        cand = (base_dir / norm).resolve()
    except OSError as exc:
        if strict:
            raise ValueError(f"Đường dẫn auxiliary model không hợp lệ: {cleaned}") from exc

    if not cand.is_relative_to(base_dir) or cand.suffix.lower() not in (".pt", ".onnx"):
        if strict:
            raise ValueError(f"Auxiliary model nằm ngoài MODELS_DIR hoặc sai định dạng (.pt/.onnx): {cleaned}")
        return None

    if strict and not cand.is_file():
        raise ValueError(f"Auxiliary model không tồn tại: {cleaned}")

    return str(cand)


def parse_auxiliary_models_spec(
    raw: Any,
    *,
    models_dir: Optional[Path] = None,
    strict: bool = False,
) -> list[AuxiliaryModelSpec]:
    """Parse cấu hình `AI_AUXILIARY_MODELS` / `auxiliary_models` thành list[AuxiliaryModelSpec]."""
    if not raw:
        return []

    items: Any = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                items = [parsed] if isinstance(parsed, dict) else parsed
            except Exception as exc:
                if strict:
                    raise ValueError(f"Cấu hình auxiliary_models JSON không hợp lệ: {exc}") from exc
                logger.warning("Invalid AI_AUXILIARY_MODELS JSON: %s", exc)
                return []
        else:
            items = [{"model_path": part.strip()} for part in stripped.split(",") if part.strip()]

    if not isinstance(items, (list, tuple)):
        if strict:
            raise ValueError("auxiliary_models phải là danh sách")
        return []

    specs: list[AuxiliaryModelSpec] = []
    for item in items:
        if isinstance(item, AuxiliaryModelSpec):
            resolved_path = _resolve_aux_model_path(
                item.model_path,
                models_dir=models_dir,
                strict=strict,
            )
            if not resolved_path:
                continue
            spec = AuxiliaryModelSpec(
                model_path=resolved_path,
                task=item.task,
                model_id=item.model_id,
                conf=item.conf,
                imgsz=item.imgsz,
                class_aliases=item.class_aliases,
                track=item.track,
            )
        elif isinstance(item, dict):
            raw_path = str(item.get("model_path") or item.get("modelPath") or item.get("path") or "").strip()
            resolved_path = _resolve_aux_model_path(
                raw_path,
                models_dir=models_dir,
                strict=strict,
            )
            if not resolved_path:
                continue
            spec = AuxiliaryModelSpec(
                model_path=resolved_path,
                task=str(item.get("task") or "detect"),
                model_id=(str(item.get("model_id") or item.get("modelId")).strip() if (item.get("model_id") or item.get("modelId")) else None),
                conf=item.get("conf"),
                imgsz=item.get("imgsz"),
                class_aliases=item.get("class_aliases") or item.get("classAliases"),
                track=bool(item.get("track", False)),
            )
        else:
            if strict:
                raise ValueError("Phần tử auxiliary_models không hợp lệ")
            continue
        if spec.model_path:
            specs.append(spec)
    return specs


class MultiModelPipeline:
    """Chạy model chính + 0..N model phụ trên cùng frame đã decode."""

    def __init__(
        self,
        primary_detector: Any,
        aux_specs: Optional[Sequence[AuxiliaryModelSpec]] = None,
        *,
        primary_tracker: Optional[PerCameraByteTracker] = None,
        camera_id: str = "CAM-01",
        device: Optional[str] = None,
        default_imgsz: Optional[int] = None,
    ) -> None:
        self.primary_detector = primary_detector
        self.aux_specs: list[AuxiliaryModelSpec] = list(aux_specs or [])
        self.primary_tracker = primary_tracker
        self.camera_id = str(camera_id or "CAM-01")
        self.device = device if device is not None else getattr(primary_detector, "device", config.DEVICE)
        self.default_imgsz = int(
            default_imgsz
            if default_imgsz is not None
            else getattr(primary_detector, "imgsz", config.MODEL_IMGSZ)
        )

        self._aux_entries: list[Optional[SharedModelEntry]] = []
        self._aux_trackers: list[Optional[PerCameraByteTracker]] = []
        self._loaded = False

    def load(self) -> "MultiModelPipeline":
        if self._loaded:
            return self
        entries: list[Optional[SharedModelEntry]] = []
        trackers: list[Optional[PerCameraByteTracker]] = []
        try:
            for idx, spec in enumerate(self.aux_specs):
                entry = shared_model_registry.acquire(
                    spec.model_path,
                    device=self.device,
                    task=spec.task,
                )
                entries.append(entry)
                if spec.track:
                    trackers.append(
                        PerCameraByteTracker(
                            camera_id=f"{self.camera_id}:aux:{idx}",
                            track_id_offset=AUX_TRACK_ID_STRIDE * (idx + 1),
                        )
                    )
                else:
                    trackers.append(None)
        except Exception:
            for ent in entries:
                shared_model_registry.release(ent)
            raise
        self._aux_entries = entries
        self._aux_trackers = trackers
        self._loaded = True
        return self

    def close(self) -> None:
        for ent in self._aux_entries:
            shared_model_registry.release(ent)
        self._aux_entries = []
        self._aux_trackers = []
        self._loaded = False

    def reset_trackers(self) -> None:
        if self.primary_tracker is not None:
            self.primary_tracker.reset()
        for tr in self._aux_trackers:
            if tr is not None:
                tr.reset()

    def _run_primary(
        self,
        frame: np.ndarray,
        *,
        primary_conf: Optional[float],
        primary_imgsz: Optional[int],
    ) -> list[Detection]:
        if isinstance(Detector, type) and isinstance(self.primary_detector, Detector):
            return self.primary_detector.detect(
                frame,
                tracker=self.primary_tracker,
                conf=primary_conf,
                imgsz=primary_imgsz,
            )
        return self.primary_detector.detect(frame)

    @staticmethod
    def _resolve_rule_min_conf(
        spec: AuxiliaryModelSpec,
        active_rules: Optional[Sequence[EffectiveRuleConfig]],
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        if not active_rules:
            return out
        for r in active_rules:
            t_cls = str(getattr(r, "target_class", "") or "").strip().lower()
            if t_cls:
                prev = out.get(t_cls)
                val = float(r.min_confidence)
                out[t_cls] = val if prev is None else min(prev, val)
        return out

    @staticmethod
    def _resolve_aux_infer_conf(
        spec: AuxiliaryModelSpec,
        active_rules: Optional[Sequence[EffectiveRuleConfig]],
        rule_class_confs: dict[str, float],
    ) -> float:
        candidates: list[float] = []
        if spec.conf is not None:
            candidates.append(float(spec.conf))
        if spec.task == "pose" and active_rules:
            for r in active_rules:
                if getattr(r, "ai_strategy_type", "") == "POSE_BEHAVIOR":
                    candidates.append(float(r.min_confidence))
        if spec.class_aliases:
            for target_cls in spec.class_aliases.values():
                if target_cls in rule_class_confs:
                    candidates.append(rule_class_confs[target_cls])
        elif rule_class_confs:
            candidates.extend(rule_class_confs.values())
        if not candidates:
            return 0.25
        return max(0.05, min(candidates))

    @staticmethod
    def _enrich_pose_persons(
        result0: Any,
        primary_dets: list[Detection],
        frame_w: int,
        frame_h: int,
        min_conf: float,
        extra_aliases: Optional[dict[str, str]],
        model_tag: str,
    ) -> list[Detection]:
        """Ghép pose keypoints lên `person` chính (IoU >= 0.25), KHÔNG nhân bản `person`."""
        boxes = getattr(result0, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(result0, "names", None) or {}
        keypoints_obj = getattr(result0, "keypoints", None)
        kp_xy_all = _to_numpy(getattr(keypoints_obj, "xy", None)) if keypoints_obj is not None else None
        kp_conf_all = _to_numpy(getattr(keypoints_obj, "conf", None)) if keypoints_obj is not None else None

        primary_persons = [d for d in primary_dets if d.class_name == PERSON]
        pose_candidates: list[tuple[tuple[int, int, int, int], float, Optional[dict[str, Any]]]] = []
        non_person_dets: list[Detection] = []

        for i, (xyxy, conf, cls) in enumerate(zip(boxes.xyxy, boxes.conf, boxes.cls)):
            conf_f = float(conf)
            if conf_f < min_conf:
                continue
            cls_name = map_class_name(names.get(int(cls), ""), extra_aliases=extra_aliases)
            if cls_name is None:
                continue
            x1 = max(0.0, min(float(xyxy[0]), frame_w))
            y1 = max(0.0, min(float(xyxy[1]), frame_h))
            x2 = max(0.0, min(float(xyxy[2]), frame_w))
            y2 = max(0.0, min(float(xyxy[3]), frame_h))
            bbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))

            if cls_name == PERSON:
                pose_summary: Optional[dict[str, Any]] = None
                if kp_xy_all is not None and i < len(kp_xy_all):
                    kp_confs_i = kp_conf_all[i] if (kp_conf_all is not None and i < len(kp_conf_all)) else None
                    pose_summary = summarize_pose_keypoints(kp_xy_all[i], kp_confs_i)
                    pose_summary["model_id"] = model_tag
                    pose_summary["pose_confidence"] = round(conf_f, 3)
                pose_candidates.append((bbox, conf_f, pose_summary))
            else:
                non_person_dets.append(
                    Detection(
                        class_name=cls_name,
                        confidence=conf_f,
                        bbox=bbox,
                        track_id=None,
                        extra={"model_id": model_tag, "aux_min_conf": float(min_conf)},
                    )
                )

        # Greedy 1-1 match pose person -> primary person theo IoU >= 0.25
        pairs: list[tuple[float, int, int]] = []
        for p_idx, p_det in enumerate(primary_persons):
            for k_idx, (pose_bbox, _pconf, _summary) in enumerate(pose_candidates):
                iou = _bbox_iou(p_det.bbox, pose_bbox)
                if iou >= POSE_PERSON_IOU_THRESHOLD:
                    pairs.append((iou, p_idx, k_idx))
        pairs.sort(key=lambda item: item[0], reverse=True)

        matched_primary: set[int] = set()
        matched_pose: set[int] = set()
        for iou, p_idx, k_idx in pairs:
            if p_idx in matched_primary or k_idx in matched_pose:
                continue
            matched_primary.add(p_idx)
            matched_pose.add(k_idx)
            summary = pose_candidates[k_idx][2]
            if summary is not None:
                enriched = dict(summary)
                enriched["match_iou"] = round(iou, 3)
                primary_persons[p_idx].extra["pose"] = enriched

        return non_person_dets

    def run(
        self,
        frame: np.ndarray,
        *,
        primary_conf: Optional[float] = None,
        primary_imgsz: Optional[int] = None,
        active_rules: Optional[Sequence[EffectiveRuleConfig]] = None,
    ) -> list[Detection]:
        """Chạy suy luận chính + phụ trên cùng `frame` và gộp kết quả (giữ nguyên số `person`)."""
        primary_dets = self._run_primary(
            frame,
            primary_conf=primary_conf,
            primary_imgsz=primary_imgsz,
        )
        if not self.aux_specs:
            return primary_dets

        if not self._loaded:
            self.load()

        frame_h, frame_w = frame.shape[:2]
        rule_class_confs = self._resolve_rule_min_conf(self.aux_specs[0], active_rules)
        merged: list[Detection] = list(primary_dets)

        for idx, spec in enumerate(self.aux_specs):
            entry = self._aux_entries[idx] if idx < len(self._aux_entries) else None
            if entry is None:
                continue

            aux_infer_conf = self._resolve_aux_infer_conf(spec, active_rules, rule_class_confs)
            aux_imgsz = int(spec.imgsz if spec.imgsz is not None else (primary_imgsz or self.default_imgsz))
            raw_results = entry.predict(
                frame,
                imgsz=aux_imgsz,
                conf=aux_infer_conf,
                device=self.device or entry.device,
            )
            result0 = raw_results[0] if isinstance(raw_results, (list, tuple)) and len(raw_results) > 0 else raw_results
            if result0 is None:
                continue

            extra_aliases = (
                {_norm_alias_key(k): v for k, v in spec.class_aliases.items()}
                if spec.class_aliases
                else None
            )
            model_tag = spec.model_id or Path(spec.model_path).stem

            if spec.task == "pose":
                aux_non_persons = self._enrich_pose_persons(
                    result0,
                    primary_dets,
                    frame_w,
                    frame_h,
                    min_conf=float(spec.conf if spec.conf is not None else aux_infer_conf),
                    extra_aliases=extra_aliases,
                    model_tag=model_tag,
                )
            else:
                raw_aux_dets = normalize_results(result0, frame_w, frame_h, extra_aliases=extra_aliases)
                aux_non_persons = []
                for d in raw_aux_dets:
                    if d.class_name == PERSON:
                        # Không nhân bản person từ model phụ
                        continue
                    min_c = rule_class_confs.get(
                        d.class_name,
                        float(spec.conf if spec.conf is not None else aux_infer_conf),
                    )
                    if d.confidence >= min_c:
                        d.extra["model_id"] = model_tag
                        d.extra["aux_min_conf"] = float(min_c)
                        aux_non_persons.append(d)

            aux_tracker = self._aux_trackers[idx] if idx < len(self._aux_trackers) else None
            if aux_tracker is not None and aux_non_persons:
                aux_non_persons = aux_tracker.update(aux_non_persons, frame=frame)
                for d in aux_non_persons:
                    d.extra["model_id"] = model_tag
                    d.extra.setdefault("aux_min_conf", float(spec.conf if spec.conf is not None else aux_infer_conf))

            merged.extend(aux_non_persons)

        return merged
