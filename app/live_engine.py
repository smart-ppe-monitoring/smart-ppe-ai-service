"""
Live Stream AI Engine — smart-ppe-ai-service.

Quét AI thời gian thực (quét tới đâu phát tới đó) phục vụ:
- Màn hình Camera trực tiếp (/cameras/[id])
- Test-UI trực quan không độ trễ
- Hỗ trợ đa dạng nguồn: RTSP, YouTube (yt-dlp), Webcam, MP4
- Điều chỉnh linh hoạt FPS hiển thị (target_fps) và FPS quét AI (ai_fps / sampling rate)
- Phát hiện xâm nhập vùng nguy hiểm (Polygon ROI) với kiểm tra điểm chân (D08.pdf Mục 2.6 & Ví dụ 5)
- Đo lường Realtime Metrics: FPS, Inference Latency, Rule Latency, End-to-End Alert Latency (D08.pdf Mục 6.3 & 9)
- Gửi bằng chứng vi phạm bất đồng bộ (MinIO + Incident Service)
"""

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import os
from pathlib import Path
import re
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np

from app import config
from app.constants import (
    CONTRACT_VERSION,
    STATE_UNKNOWN,
    TELEMETRY_MAX_E2E_ALERT_LATENCY_MS,
    TELEMETRY_MAX_FPS,
    TELEMETRY_MAX_FRAME_COUNT,
    TELEMETRY_MAX_LATENCY_MS,
    TELEMETRY_MAX_P95_LATENCY_MS,
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
    VIOLATION_RESTRICTED_AREA,
)
from app.detection.adapter import PERSON, filter_detections_by_confidence
from app.detection.detector import Detector, DetectorError, compute_inference_conf
from app.detection.model_registry import shared_model_registry
from app.detection.multi_model import AuxiliaryModelSpec, MultiModelPipeline, parse_auxiliary_models_spec
from app.detection.tracker import PerCameraByteTracker
from app.association.associator import associate
from app.rules.catalog import EffectiveRuleConfig, normalize_rule_code, rule_catalog_registry
from app.rules.engine import default_rule_engine
from app.rules.safety import PersonState, evaluate as evaluate_safety, is_inside_roi
from app.rules.confirmation import ViolationConfirmation
from app.rules.deduplication import ViolationDeduplicator, ViolationEvent as DedupEvent
from app.evidence.snapshot import save_evidence
from app.video.scene_cut import SceneCutDetector
from app.video.video_reader import VideoReader, VideoSourceError, is_youtube_url, mask_source
from app.video.visualizer import draw_detections, draw_roi_polygons
from app.main import _build_violation_event
from app.events import dispatch_event
from app.observability import (
    ai_inference_duration_seconds,
    generate_trace_id,
    reset_trace_id,
    set_trace_id,
)

logger = logging.getLogger("live_engine")

# Định danh camera/site được ghép vào MinIO object key và snapshot URL → chỉ cho phép ký tự an toàn.
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", re.IGNORECASE)

# Giới hạn số phiên live đồng thời mặc định (có thể cập nhật động qua Identity SystemConfig / LIVE_MAX_SESSIONS).
DEFAULT_MAX_LIVE_SESSIONS = max(1, int(os.getenv("LIVE_MAX_SESSIONS", str(config.LIVE_MAX_SESSIONS_DEFAULT))))
MAX_LIVE_SESSIONS = DEFAULT_MAX_LIVE_SESSIONS

# Giới hạn hình học ROI để tránh tiêu tốn CPU mỗi frame.
MAX_ROI_POLYGONS = 16
MAX_ROI_POINTS = 64
MIN_CONFIRMATION_DURATION_S = 0.5
RECONNECT_BASE_DELAY_S = 1.0
RECONNECT_MAX_DELAY_S = 30.0

# Pool tái sử dụng Detector giữa các phiên để chuyển video không bị trễ 2-3 giây nạp lại PyTorch weights
_DETECTOR_POOL_LOCK = threading.Lock()
_DETECTOR_POOL: List[Tuple[str, Any, threading.Lock]] = []
_DETECTOR_POOL_CAP = DEFAULT_MAX_LIVE_SESSIONS * 2


def _set_detector_pool_cap(max_sessions: int) -> None:
    global _DETECTOR_POOL_CAP
    with _DETECTOR_POOL_LOCK:
        _DETECTOR_POOL_CAP = max(2, int(max_sessions) * 2)


def _is_mock_detector_cls() -> bool:
    """Kiểm tra xem class Detector có đang bị unittest.mock.patch trong test hay không."""
    return (
        not isinstance(Detector, type)
        or getattr(Detector, "__module__", "").startswith("unittest.mock")
    )


def _acquire_detector(model_path: str, conf: float, device: str, imgsz: int) -> Tuple[Any, Optional[threading.Lock]]:
    """Lấy Detector đã nạp sẵn từ pool (nếu rảnh) hoặc khởi tạo mới."""
    if _is_mock_detector_cls():
        det = Detector(model_path=model_path, conf=conf, device=device, imgsz=imgsz).load()
        return det, None

    norm_key = str(Path(model_path).resolve()) if model_path else str(config.YOLO_MODEL_PATH)
    with _DETECTOR_POOL_LOCK:
        for idx, (key, det, use_lock) in enumerate(_DETECTOR_POOL):
            if key == norm_key and use_lock.acquire(blocking=False):
                # Promote hit to MRU tail for LRU eviction
                _DETECTOR_POOL.pop(idx)
                _DETECTOR_POOL.append((key, det, use_lock))
                det.conf = conf
                det.imgsz = imgsz
                det.reset_tracker()
                return det, use_lock

        # Evict idle LRU detectors BEFORE loading new weights into RAM to avoid 2x memory spike on hot-reload
        while len(_DETECTOR_POOL) >= max(1, _DETECTOR_POOL_CAP):
            evict_idx = None
            for idx, (_k, _d, candidate_lock) in enumerate(_DETECTOR_POOL):
                if candidate_lock.acquire(blocking=False):
                    candidate_lock.release()
                    evict_idx = idx
                    break
            if evict_idx is None:
                break
            _DETECTOR_POOL.pop(evict_idx)

    # Chưa có sẵn trong pool -> tải mới ngoài lock để không chặn luồng khác
    det = Detector(model_path=model_path, conf=conf, device=device, imgsz=imgsz).load()
    use_lock = threading.Lock()
    use_lock.acquire()
    with _DETECTOR_POOL_LOCK:
        while len(_DETECTOR_POOL) >= _DETECTOR_POOL_CAP:
            evict_idx = None
            for idx, (_k, _d, candidate_lock) in enumerate(_DETECTOR_POOL):
                if candidate_lock.acquire(blocking=False):
                    candidate_lock.release()
                    evict_idx = idx
                    break
            if evict_idx is None:
                break
            _DETECTOR_POOL.pop(evict_idx)
        if len(_DETECTOR_POOL) < _DETECTOR_POOL_CAP:
            _DETECTOR_POOL.append((norm_key, det, use_lock))
    return det, use_lock


def preload_detector(model_path: Optional[str] = None) -> None:
    """Nạp trước trọng số YOLO vào SharedModelRegistry và chạy 1 frame nháp để xóa độ trễ khởi động."""
    if _is_mock_detector_cls():
        return
    target_model = model_path or config.YOLO_MODEL_PATH
    try:
        entry = shared_model_registry.acquire(
            target_model,
            device=config.DEVICE,
            task="detect",
        )
        try:
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            entry.predict(
                dummy,
                imgsz=config.MODEL_IMGSZ,
                conf=config.CONFIDENCE_THRESHOLD,
                device=entry.device,
            )
        finally:
            shared_model_registry.release(entry)
        logger.info("Preloaded and warmed up shared YOLO model: %s", target_model)
    except Exception as e:
        logger.debug("Model preload skipped for %s: %s", target_model, e)


def evict_unused_detectors(keep_model_path: Optional[str] = None) -> int:
    """Giải phóng các trọng số/Detector đang rảnh không khớp keep_model_path sau hot-reload."""
    keep_norm = _normalize_model_path(keep_model_path) if keep_model_path else ""
    removed = shared_model_registry.evict_idle(keep_model_path=keep_model_path)
    with _DETECTOR_POOL_LOCK:
        kept: List[Tuple[str, Any, threading.Lock]] = []
        for entry_key, det, use_lock in _DETECTOR_POOL:
            same_model = bool(keep_norm and _normalize_model_path(entry_key) == keep_norm)
            if not same_model and use_lock.acquire(blocking=False):
                use_lock.release()
                removed += 1
                continue
            kept.append((entry_key, det, use_lock))
        _DETECTOR_POOL[:] = kept
    return removed


def _make_splash_jpeg(title: str, subtitle: str = "") -> Optional[bytes]:
    """Tạo frame chờ (splash screen) tức thì để trình duyệt không hiển thị khung đen khi đang mở nguồn."""
    canvas = np.full((360, 640, 3), (22, 27, 34), dtype=np.uint8)
    cv2.rectangle(canvas, (16, 16), (624, 344), (48, 54, 61), 1)
    cv2.putText(canvas, title[:55], (36, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (88, 166, 255), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle[:70], (36, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 190, 200), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


class LiveSessionLimitError(Exception):
    """Vượt quá số phiên live đồng thời cho phép."""


def _validate_safe_id(value: Any, field_name: str) -> str:
    s = str(value)
    if not SAFE_ID_RE.match(s):
        raise ValueError(f"{field_name} không hợp lệ (chỉ chấp nhận [A-Za-z0-9_-], tối đa 64 ký tự)")
    return s


def _extract_point_xy(pt: Any) -> Optional[Tuple[float, float]]:
    if isinstance(pt, dict) and "x" in pt and "y" in pt:
        return float(pt["x"]), float(pt["y"])
    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        return float(pt[0]), float(pt[1])
    return None


def _normalize_roi_input(roi_polygons: Optional[List[Any]]) -> List[Any]:
    """Chuẩn hóa định dạng roiPolygon từ camera-service ([{x,y}, ...]) hoặc polygon list."""
    if not roi_polygons:
        return []
    if (
        isinstance(roi_polygons, (list, tuple))
        and len(roi_polygons) >= 3
        and isinstance(roi_polygons[0], dict)
        and "x" in roi_polygons[0]
        and "y" in roi_polygons[0]
    ):
        return [list(roi_polygons)]
    return list(roi_polygons)


def _validate_roi_polygons(roi_polygons: Optional[List[Any]]) -> List[Any]:
    """Phòng thủ tầng core: giới hạn số polygon/số đỉnh ROI và chuẩn hóa shape."""
    normalized = _normalize_roi_input(roi_polygons)
    if not normalized:
        return []
    if len(normalized) > MAX_ROI_POLYGONS:
        raise ValueError(f"roi_polygons phải là danh sách tối đa {MAX_ROI_POLYGONS} polygon")
    for poly in normalized:
        pts = poly.get("points", []) if isinstance(poly, dict) else poly
        if not isinstance(pts, (list, tuple)) or len(pts) > MAX_ROI_POINTS:
            raise ValueError(f"Mỗi polygon ROI tối đa {MAX_ROI_POINTS} điểm")
    return normalized


def resolve_roi_polygons_for_frame(roi_polygons: List[Any], frame_w: int, frame_h: int) -> List[List[Tuple[int, int]]]:
    """Chuyển đổi ROI dạng normalized [0..1] hoặc [{x, y}] sang tọa độ pixel thực tế của frame."""
    if not roi_polygons or frame_w <= 0 or frame_h <= 0:
        return []
    resolved: List[List[Tuple[int, int]]] = []
    for poly in roi_polygons:
        raw_pts = poly.get("points", []) if isinstance(poly, dict) else poly
        coords: List[Tuple[float, float]] = []
        for item in raw_pts:
            xy = _extract_point_xy(item)
            if xy is not None:
                coords.append(xy)
        if len(coords) < 3:
            continue
        is_normalized = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in coords)
        if is_normalized:
            resolved.append([(int(round(x * frame_w)), int(round(y * frame_h))) for x, y in coords])
        else:
            resolved.append([(int(round(x)), int(round(y))) for x, y in coords])
    return resolved


def _extract_object_key_from_url(url: Optional[str]) -> Optional[str]:
    if not url or not isinstance(url, str):
        return None
    try:
        path = urlparse(url).path
    except Exception:
        path = url.split("?")[0]
    match = re.search(r"(?:^|/)(evidences/.+)$", path)
    if match:
        return match.group(1)
    return None


def _normalize_model_path(raw: Optional[str]) -> str:
    val = (raw or "").strip()
    if not val:
        return ""
    try:
        return str(Path(val).resolve())
    except OSError:
        return val


def _compute_changed_rule_codes(
    old_rules: List[EffectiveRuleConfig],
    new_rules: List[EffectiveRuleConfig],
) -> set[str]:
    """So sánh 2 mảng EffectiveRuleConfig và trả về đúng các `code` có thay đổi nhạy cảm."""
    old_map = {r.code: r.fingerprint() for r in old_rules}
    new_map = {r.code: r.fingerprint() for r in new_rules}
    changed: set[str] = set()
    for code in set(old_map.keys()) | set(new_map.keys()):
        if old_map.get(code) != new_map.get(code):
            changed.add(code)
    return changed


class LiveStreamSession:
    """Phiên xử lý và phát luồng video trực tiếp với AI (YOLO + ByteTrack + Rules)."""

    def __init__(
        self,
        camera_id: str,
        source: Any,
        site_id: Optional[str] = None,
        zone_id: Optional[str] = None,
        camera_uuid: Optional[str] = None,
        model_path: Optional[str] = None,
        model_version_id: Optional[str] = None,
        model_override: bool = False,
        model_capabilities: Optional[Dict[str, Any]] = None,
        target_fps: float = 25.0,
        ai_fps: float = 15.0,
        roi_polygons: Optional[List[Any]] = None,
        confirmation_duration_s: float = 2.0,
        confirmation_duration_vest_s: Optional[float] = None,
        confirmation_duration_restricted_s: Optional[float] = None,
        cooldown_s: Optional[float] = None,
        confidence_threshold: Optional[float] = None,
        enable_no_helmet: bool = True,
        enable_no_vest: bool = True,
        enable_restricted_area: bool = True,
        rule_configs: Optional[List[EffectiveRuleConfig]] = None,
        config_version: int = 1,
        enable_scene_cut: bool = True,
        draw_hud: bool = True,
        dispatch_enabled: bool = True,
        auto_reconnect: bool = False,
        loop_on_eof: bool = False,
        managed: bool = False,
        logical_source: Optional[str] = None,
        trusted_internal_media: bool = False,
        owner_user_id: Optional[str] = None,
        owner_site_id: Optional[str] = None,
        auxiliary_models: Optional[List[Any]] = None,
    ):
        self.camera_id = _validate_safe_id(camera_id, "camera_id")
        self.source = source
        self.logical_source: Optional[str] = logical_source or (source if isinstance(source, str) else None)
        self.trusted_internal_media: bool = bool(trusted_internal_media)
        # site_id mặc định lấy từ cấu hình service (không tin dữ liệu client)
        self.site_id = _validate_safe_id(site_id if site_id is not None else config.SITE_CODE, "site_id")
        self.zone_id: Optional[str] = (
            str(zone_id) if zone_id and UUID_RE.match(str(zone_id)) else (str(zone_id) if zone_id else None)
        )
        self.camera_uuid = _validate_safe_id(camera_uuid, "camera_uuid") if camera_uuid else None
        self.model_path = model_path or config.YOLO_MODEL_PATH
        self.model_version_id: Optional[str] = (
            str(model_version_id)
            if model_version_id and UUID_RE.match(str(model_version_id))
            else None
        )
        self.model_override: bool = bool(model_override)
        self.model_capabilities: Optional[Dict[str, Any]] = (
            dict(model_capabilities) if isinstance(model_capabilities, dict) else None
        )
        raw_aux = (
            auxiliary_models
            if auxiliary_models is not None
            else (
                (self.model_capabilities or {}).get("auxiliaryModels")
                or getattr(config, "AI_AUXILIARY_MODELS", "")
            )
        )
        models_root = Path(
            getattr(config, "MODELS_DIR", Path(__file__).resolve().parent.parent / "models")
        ).resolve()
        self.auxiliary_models: List[AuxiliaryModelSpec] = parse_auxiliary_models_spec(
            raw_aux,
            models_dir=models_root,
            strict=bool(raw_aux),
        )
        self._per_cam_tracker: Optional[PerCameraByteTracker] = None
        self._multi_model_pipeline: Optional[MultiModelPipeline] = None
        self._pending_aux_reload: bool = False
        self.target_fps = max(1.0, min(60.0, float(target_fps)))
        self.ai_fps = max(1.0, min(self.target_fps, float(ai_fps)))
        self.roi_polygons = _validate_roi_polygons(roi_polygons)
        self.confirmation_duration_s = max(MIN_CONFIRMATION_DURATION_S, float(confirmation_duration_s))
        self.confirmation_duration_vest_s = max(
            MIN_CONFIRMATION_DURATION_S,
            float(confirmation_duration_vest_s if confirmation_duration_vest_s is not None else config.CONFIRMATION_DURATION_VEST_S)
        )
        # None => thời gian xác nhận Vùng cấm theo thời gian xác nhận Mũ một cách động
        self._confirmation_duration_restricted_override: Optional[float] = None
        self.confirmation_duration_restricted_s = confirmation_duration_restricted_s
        self.cooldown_s = max(
            1.0,
            float(cooldown_s if cooldown_s is not None else config.COOLDOWN_DURATION_S),
        )
        self.confidence_threshold = max(
            0.05,
            min(
                1.0,
                float(confidence_threshold if confidence_threshold is not None else config.CONFIDENCE_THRESHOLD),
            ),
        )
        self.enable_no_helmet = bool(enable_no_helmet)
        self.enable_no_vest = bool(enable_no_vest)
        self.enable_restricted_area = bool(enable_restricted_area)
        self.config_version: int = max(1, int(config_version or 1))
        if rule_configs is not None and len(rule_configs) > 0:
            self.rule_configs: List[EffectiveRuleConfig] = list(rule_configs)
            self._sync_legacy_flags_from_rule_configs()
        else:
            self.rule_configs = rule_catalog_registry.build_effective_rules_from_legacy(
                enable_no_helmet=self.enable_no_helmet,
                enable_no_vest=self.enable_no_vest,
                enable_restricted_area=self.enable_restricted_area,
                helmet_confirmation_s=self.confirmation_duration_s,
                vest_confirmation_s=self.confirmation_duration_vest_s,
                restricted_confirmation_s=self.confirmation_duration_restricted_s,
                cooldown_s=self.cooldown_s,
                confidence_threshold=self.confidence_threshold,
            )
        self.enable_scene_cut = bool(enable_scene_cut)
        self.draw_hud = bool(draw_hud)
        # Cho phép upload MinIO + bắn sự kiện tới Incident Service (tắt cho môi trường test)
        self.dispatch_enabled = bool(dispatch_enabled)
        self.auto_reconnect = bool(auto_reconnect)
        self.loop_on_eof = bool(loop_on_eof)
        self.managed = bool(managed)
        self.owner_user_id: Optional[str] = owner_user_id
        self.owner_site_id: Optional[str] = owner_site_id
        self._sync_camera_uuid: Optional[str] = None
        self.reconnect_count = 0
        self.last_frame_at: Optional[float] = None

        # Trạng thái phiên
        self.status = "initializing"  # initializing, running, paused, stopped, error
        self.error_message: Optional[str] = None
        self._stop_requested = threading.Event()
        self._closed = threading.Event()
        self._ended_at: Optional[float] = None
        self._viewer_lock = threading.Lock()
        self._active_viewers: int = 0
        self._thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._frame_condition = threading.Condition(self._lock)

        # Single-slot buffer cho AI Worker Thread (luôn lấy frame mới nhất, không gây nghẽn luồng phát 25 FPS)
        self._ai_lock = threading.Lock()
        self._ai_cond = threading.Condition(self._ai_lock)
        self._pending_ai_item: Optional[Tuple[int, np.ndarray, float]] = None
        self._pending_ai_reset: bool = False
        self._pending_rule_resets: set[str] = set()
        self._ai_done = False

        # Bộ ổn định track_id qua các nhịp sampling AI để tránh đứt chuỗi xác nhận vi phạm
        self._track_alias: Dict[int, int] = {}
        self._track_last_bbox: Dict[int, Tuple[float, float, float, float]] = {}
        self._track_last_seen: Dict[int, float] = {}

        # Frame buffer JPEG mới nhất phục vụ MJPEG stream (khởi tạo ngay frame splash để không bị màn hình đen)
        self.latest_jpeg_bytes: Optional[bytes] = _make_splash_jpeg(
            f"CAM: {self.camera_id} - DANG KET NOI LUONG VIDEO...",
            "He thong dang mo nguon phat & khoi tao AI...",
        )
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._jpeg_seq = 1 if self.latest_jpeg_bytes else 0
        self.frame_number = 0
        self.start_time = time.time()

        # Cache kết quả quét AI cho các frame nằm giữa nhịp sampling
        self._last_detections: list = []
        self._last_person_states: list = []
        self._last_counts = {"person": 0, "helmet": 0, "safety_vest": 0}

        # Rolling telemetry window để đẩy định kỳ sang Reporting Service
        self._infer_latencies_ms: List[float] = []
        self._e2e_latencies_ms: List[float] = []
        self._telemetry_frames_delta: int = 0
        self._telemetry_window_start_t: Optional[float] = None
        self._telemetry_paused_at_t: Optional[float] = None

        # Realtime Metrics (D08.pdf Mục 2.8 & 6.3)
        self.metrics: Dict[str, Any] = {
            "fps": 0.0,
            "target_fps": self.target_fps,
            "ai_fps": self.ai_fps,
            "ai_fps_actual": 0.0,
            "inference_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "rule_latency_ms": 0.0,
            "e2e_alert_latency_ms": 0.0,
            "active_persons": 0,
            "active_violations": 0,
            "reconnect_count": 0,
            "counts": self._last_counts,
        }
        self.recent_violations: List[Dict[str, Any]] = []

        # Thread pool riêng phục vụ lưu & upload bằng chứng không làm nghẽn video
        self._evidence_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"ev-{self.camera_id}")
        self._evidence_semaphore = threading.BoundedSemaphore(16)

    @property
    def confirmation_duration_restricted_s(self) -> float:
        """Thời gian xác nhận Vùng cấm đang hiệu lực (override riêng hoặc theo Mũ khi chưa cấu hình)."""
        override = getattr(self, "_confirmation_duration_restricted_override", None)
        return float(override) if override is not None else float(self.confirmation_duration_s)

    @confirmation_duration_restricted_s.setter
    def confirmation_duration_restricted_s(self, value: Optional[float]) -> None:
        self._confirmation_duration_restricted_override = (
            max(MIN_CONFIRMATION_DURATION_S, float(value)) if value is not None else None
        )

    def _sync_legacy_flags_from_rule_configs(self) -> None:
        """Đồng bộ các trường phẳng lõi từ self.rule_configs để tương thích ngược với API/UI cũ."""
        by_code = {r.code: r for r in self.rule_configs}
        r_helmet = by_code.get(VIOLATION_NO_HELMET)
        r_vest = by_code.get(VIOLATION_NO_VEST)
        r_restricted = by_code.get(VIOLATION_RESTRICTED_AREA)
        if r_helmet is not None:
            self.enable_no_helmet = bool(r_helmet.enabled)
            self.confirmation_duration_s = max(MIN_CONFIRMATION_DURATION_S, float(r_helmet.confirmation_seconds))
            self.cooldown_s = max(1.0, float(r_helmet.cooldown_seconds))
            self.confidence_threshold = max(0.05, min(1.0, float(r_helmet.min_confidence)))
        if r_vest is not None:
            self.enable_no_vest = bool(r_vest.enabled)
            self.confirmation_duration_vest_s = max(MIN_CONFIRMATION_DURATION_S, float(r_vest.confirmation_seconds))
        if r_restricted is not None:
            self.enable_restricted_area = bool(r_restricted.enabled)
            self.confirmation_duration_restricted_s = max(
                MIN_CONFIRMATION_DURATION_S, float(r_restricted.confirmation_seconds)
            )

    def _sync_rule_configs_from_legacy_flags(
        self,
        *,
        enable_no_helmet: Optional[bool] = None,
        enable_no_vest: Optional[bool] = None,
        enable_restricted_area: Optional[bool] = None,
        confirmation_duration_s: Optional[float] = None,
        confirmation_duration_vest_s: Optional[float] = None,
        confirmation_duration_restricted_s: Optional[float] = None,
        cooldown_s: Optional[float] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        """Đồng bộ ngược thay đổi từ tham số phẳng cũ vào mảng self.rule_configs."""
        by_code = {r.code: r for r in self.rule_configs}
        # Bảo đảm 3 quy tắc lõi luôn tồn tại
        for core_code in (VIOLATION_NO_HELMET, VIOLATION_NO_VEST, VIOLATION_RESTRICTED_AREA):
            if core_code not in by_code:
                parsed = rule_catalog_registry.parse_effective_rule_item({"code": core_code})
                if parsed is not None:
                    self.rule_configs.append(parsed)
                    by_code[core_code] = parsed

        if enable_no_helmet is not None and VIOLATION_NO_HELMET in by_code:
            by_code[VIOLATION_NO_HELMET].enabled = bool(enable_no_helmet)
        if enable_no_vest is not None and VIOLATION_NO_VEST in by_code:
            by_code[VIOLATION_NO_VEST].enabled = bool(enable_no_vest)
        if enable_restricted_area is not None and VIOLATION_RESTRICTED_AREA in by_code:
            by_code[VIOLATION_RESTRICTED_AREA].enabled = bool(enable_restricted_area)

        if confirmation_duration_s is not None and VIOLATION_NO_HELMET in by_code:
            by_code[VIOLATION_NO_HELMET].confirmation_seconds = self.confirmation_duration_s
            if (
                confirmation_duration_restricted_s is None
                and self._confirmation_duration_restricted_override is None
                and VIOLATION_RESTRICTED_AREA in by_code
            ):
                by_code[VIOLATION_RESTRICTED_AREA].confirmation_seconds = self.confirmation_duration_s
        if confirmation_duration_vest_s is not None and VIOLATION_NO_VEST in by_code:
            by_code[VIOLATION_NO_VEST].confirmation_seconds = self.confirmation_duration_vest_s
        if confirmation_duration_restricted_s is not None and VIOLATION_RESTRICTED_AREA in by_code:
            by_code[VIOLATION_RESTRICTED_AREA].confirmation_seconds = self.confirmation_duration_restricted_s

        if cooldown_s is not None:
            for core_code in (VIOLATION_NO_HELMET, VIOLATION_NO_VEST, VIOLATION_RESTRICTED_AREA):
                if core_code in by_code:
                    by_code[core_code].cooldown_seconds = self.cooldown_s
        if confidence_threshold is not None:
            for core_code in (VIOLATION_NO_HELMET, VIOLATION_NO_VEST, VIOLATION_RESTRICTED_AREA):
                if core_code in by_code:
                    by_code[core_code].min_confidence = self.confidence_threshold

    def update_config(
        self,
        target_fps: Optional[float] = None,
        ai_fps: Optional[float] = None,
        roi_polygons: Optional[List[Any]] = None,
        enable_no_helmet: Optional[bool] = None,
        enable_no_vest: Optional[bool] = None,
        enable_restricted_area: Optional[bool] = None,
        enable_scene_cut: Optional[bool] = None,
        confirmation_duration_s: Optional[float] = None,
        confirmation_duration_vest_s: Optional[float] = None,
        confirmation_duration_restricted_s: Optional[float] = None,
        cooldown_s: Optional[float] = None,
        confidence_threshold: Optional[float] = None,
        dispatch_enabled: Optional[bool] = None,
        auto_reconnect: Optional[bool] = None,
        loop_on_eof: Optional[bool] = None,
        rule_configs: Optional[List[EffectiveRuleConfig]] = None,
        config_version: Optional[int] = None,
        zone_id: Optional[str] = None,
        model_override: Optional[bool] = None,
        model_capabilities: Optional[Dict[str, Any]] = None,
        auxiliary_models: Optional[List[Any]] = None,
    ) -> set[str]:
        """Cập nhật nóng (hot-update) cấu hình trong khi luồng đang phát.

        Trả về tập các mã quy tắc có thay đổi đã được xếp hàng reset chọn lọc trên `ViolationConfirmation`.
        """
        changed_codes: set[str] = set()
        with self._lock:
            old_rules = [
                EffectiveRuleConfig(
                    code=r.code,
                    category=r.category,
                    display_name_vi=r.display_name_vi,
                    display_name_en=r.display_name_en,
                    color_hex=r.color_hex,
                    ai_strategy_type=r.ai_strategy_type,
                    ai_rule_metadata=dict(r.ai_rule_metadata),
                    enabled=r.enabled,
                    confirmation_seconds=r.confirmation_seconds,
                    cooldown_seconds=r.cooldown_seconds,
                    min_confidence=r.min_confidence,
                    grace_seconds=r.grace_seconds,
                    effective_severity=r.effective_severity,
                    schedules=list(r.schedules),
                    extra_params=dict(r.extra_params),
                    model_supported=r.model_supported,
                    effective_source=r.effective_source,
                    is_archived=r.is_archived,
                    sort_order=r.sort_order,
                )
                for r in self.rule_configs
            ]

            if target_fps is not None:
                self.target_fps = max(1.0, min(60.0, float(target_fps)))
                self.metrics["target_fps"] = self.target_fps
                if ai_fps is None and self.ai_fps > self.target_fps:
                    self.ai_fps = self.target_fps
                    self.metrics["ai_fps"] = self.ai_fps
            if ai_fps is not None:
                self.ai_fps = max(1.0, min(self.target_fps, float(ai_fps)))
                self.metrics["ai_fps"] = self.ai_fps
            if roi_polygons is not None:
                self.roi_polygons = _validate_roi_polygons(roi_polygons)
            if zone_id is not None:
                self.zone_id = str(zone_id) if zone_id else None
            if model_override is not None:
                self.model_override = bool(model_override)
            if model_capabilities is not None:
                self.model_capabilities = dict(model_capabilities)
            models_root = Path(
                getattr(config, "MODELS_DIR", Path(__file__).resolve().parent.parent / "models")
            ).resolve()
            aux_changed = False
            if auxiliary_models is not None:
                self.auxiliary_models = parse_auxiliary_models_spec(
                    auxiliary_models,
                    models_dir=models_root,
                    strict=True,
                )
                aux_changed = True
            elif (
                model_capabilities is not None
                and isinstance(model_capabilities, dict)
                and "auxiliaryModels" in model_capabilities
            ):
                raw_caps_aux = model_capabilities.get("auxiliaryModels")
                self.auxiliary_models = parse_auxiliary_models_spec(
                    raw_caps_aux,
                    models_dir=models_root,
                    strict=bool(raw_caps_aux),
                )
                aux_changed = True
            if config_version is not None:
                self.config_version = max(1, int(config_version))

            if rule_configs is not None:
                self.rule_configs = list(rule_configs)
                self._sync_legacy_flags_from_rule_configs()
            else:
                if enable_no_helmet is not None:
                    self.enable_no_helmet = bool(enable_no_helmet)
                if enable_no_vest is not None:
                    self.enable_no_vest = bool(enable_no_vest)
                if enable_restricted_area is not None:
                    self.enable_restricted_area = bool(enable_restricted_area)
                if confirmation_duration_s is not None:
                    self.confirmation_duration_s = max(MIN_CONFIRMATION_DURATION_S, float(confirmation_duration_s))
                if confirmation_duration_vest_s is not None:
                    self.confirmation_duration_vest_s = max(MIN_CONFIRMATION_DURATION_S, float(confirmation_duration_vest_s))
                if confirmation_duration_restricted_s is not None:
                    self.confirmation_duration_restricted_s = confirmation_duration_restricted_s
                if cooldown_s is not None:
                    self.cooldown_s = max(1.0, float(cooldown_s))
                if confidence_threshold is not None:
                    self.confidence_threshold = max(0.05, min(1.0, float(confidence_threshold)))
                self._sync_rule_configs_from_legacy_flags(
                    enable_no_helmet=enable_no_helmet,
                    enable_no_vest=enable_no_vest,
                    enable_restricted_area=enable_restricted_area,
                    confirmation_duration_s=confirmation_duration_s,
                    confirmation_duration_vest_s=confirmation_duration_vest_s,
                    confirmation_duration_restricted_s=confirmation_duration_restricted_s,
                    cooldown_s=cooldown_s,
                    confidence_threshold=confidence_threshold,
                )

            if enable_scene_cut is not None:
                self.enable_scene_cut = bool(enable_scene_cut)
            if dispatch_enabled is not None:
                self.dispatch_enabled = bool(dispatch_enabled)
            if auto_reconnect is not None:
                self.auto_reconnect = bool(auto_reconnect)
            if loop_on_eof is not None:
                self.loop_on_eof = bool(loop_on_eof)

            changed_codes = _compute_changed_rule_codes(old_rules, self.rule_configs)

        if changed_codes or aux_changed:
            with self._ai_lock:
                if changed_codes:
                    self._pending_rule_resets.update(changed_codes)
                if aux_changed:
                    self._pending_aux_reload = True
                self._ai_cond.notify()

        logger.info(
            "[%s] Config updated (v%d, selective_reset=%s): target_fps=%.1f, ai_fps=%.1f, conf=%.2f, cooldown=%.1fs, helmet=%s, vest=%s, restricted=%s, rules=%d",
            self.camera_id, self.config_version, sorted(changed_codes),
            self.target_fps, self.ai_fps,
            self.confidence_threshold, self.cooldown_s,
            self.enable_no_helmet, self.enable_no_vest, self.enable_restricted_area,
            len(self.rule_configs),
        )
        return changed_codes

    def get_active_config(self) -> Dict[str, Any]:
        """Trả về cấu hình đang áp dụng thực tế của phiên (thread-safe)."""
        with self._lock:
            return {
                "model_path": self.model_path,
                "model_override": self.model_override,
                "zone_id": self.zone_id,
                "config_version": self.config_version,
                "target_fps": self.target_fps,
                "ai_fps": self.ai_fps,
                "confidence_threshold": self.confidence_threshold,
                "confirmation_duration_s": self.confirmation_duration_s,
                "confirmation_duration_vest_s": self.confirmation_duration_vest_s,
                "confirmation_duration_restricted_s": self.confirmation_duration_restricted_s,
                "cooldown_s": self.cooldown_s,
                "enable_no_helmet": self.enable_no_helmet,
                "enable_no_vest": self.enable_no_vest,
                "enable_restricted_area": self.enable_restricted_area,
                "enable_scene_cut": self.enable_scene_cut,
                "auxiliary_models": [
                    {
                        "model_path": s.model_path,
                        "task": s.task,
                        "model_id": s.model_id,
                        "conf": s.conf,
                        "track": s.track,
                    }
                    for s in self.auxiliary_models
                ],
                "rule_configs": [r.to_summary_dict() for r in self.rule_configs],
            }

    def get_stats_snapshot(self) -> Dict[str, Any]:
        """Trả về bản sao nông (thread-safe) của metrics & recent_violations."""
        with self._lock:
            metrics_copy = dict(self.metrics)
            raw_counts = metrics_copy.get("counts")
            if isinstance(raw_counts, dict):
                metrics_copy["counts"] = dict(raw_counts)
            return {
                "metrics": metrics_copy,
                "recent_violations": [dict(v) for v in self.recent_violations],
            }

    def acquire_viewer(self, max_viewers: Optional[int] = None) -> bool:
        limit = (
            max(1, int(max_viewers))
            if max_viewers is not None
            else max(1, int(getattr(config, "LIVE_MAX_VIEWERS_PER_CAMERA", 8)))
        )
        with self._viewer_lock:
            if self._stop_requested.is_set() or self._closed.is_set():
                return False
            if self._active_viewers >= limit:
                return False
            self._active_viewers += 1
            return True

    def release_viewer(self) -> None:
        with self._viewer_lock:
            self._active_viewers = max(0, self._active_viewers - 1)

    @property
    def active_viewers(self) -> int:
        with self._viewer_lock:
            return self._active_viewers

    def start(self):
        """Khởi động tiến trình đọc video và suy luận AI trong background thread."""
        if self._closed.is_set():
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop_requested.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"live-engine-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def _shutdown_evidence_executor(self, timeout_s: float = 1.5) -> None:
        """Giải phóng ThreadPoolExecutor có giới hạn thời gian chờ để không rò rỉ hoặc treo tắt phiên."""
        executor = getattr(self, "_evidence_executor", None)
        if executor is None:
            return

        def _wait_shutdown() -> None:
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=True)
            except Exception:
                pass

        try:
            drain_thread = threading.Thread(target=_wait_shutdown, daemon=True)
            drain_thread.start()
            drain_thread.join(timeout=max(0.1, float(timeout_s)))
            if drain_thread.is_alive():
                try:
                    executor.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    executor.shutdown(wait=False)
        except Exception:
            try:
                executor.shutdown(wait=False)
            except Exception:
                pass

    def stop(self):
        """Dừng phiên và giải phóng toàn bộ tài nguyên."""
        self._stop_requested.set()
        self._closed.set()
        with self._ai_lock:
            self._ai_done = True
            self._ai_cond.notify_all()
        with self._lock:
            self._latest_raw_frame = None
            self._frame_condition.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._ai_thread and self._ai_thread.is_alive():
            self._ai_thread.join(timeout=2.0)
        self._shutdown_evidence_executor()
        self.status = "stopped"
        if self._ended_at is None:
            self._ended_at = time.time()
        logger.info("[%s] LiveStreamSession stopped cleanly", self.camera_id)

    def _stabilize_person_tracks(self, detections: list, t_s: float) -> None:
        """Giữ ổn định track_id của person khi ByteTrack bị nhảy ID giữa các nhịp sampling AI."""
        # Dọn các track đã biến mất quá 2.0s
        for sid in list(self._track_last_seen.keys()):
            if t_s - self._track_last_seen[sid] > 2.0:
                self._track_last_seen.pop(sid, None)
                self._track_last_bbox.pop(sid, None)
        for raw_id, sid in list(self._track_alias.items()):
            if sid not in self._track_last_seen:
                self._track_alias.pop(raw_id, None)

        person_dets = [d for d in detections if getattr(d, "class_name", "") == PERSON and getattr(d, "track_id", None) is not None]
        claimed_stable_ids = {
            self._track_alias[d.track_id]
            for d in person_dets
            if d.track_id in self._track_alias
        }

        for d in person_dets:
            raw_id = d.track_id
            if raw_id in self._track_alias:
                stable_id = self._track_alias[raw_id]
            else:
                # Kiểm tra xem có track ổn định nào vừa mất (<1.2s) ở ngay vị trí này không
                bx1, by1, bx2, by2 = d.bbox
                cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                bh = max(1.0, float(by2 - by1))
                best_sid = None
                best_dist = float("inf")
                for sid, last_bbox in self._track_last_bbox.items():
                    if sid in claimed_stable_ids:
                        continue
                    dt_lost = t_s - self._track_last_seen.get(sid, -999.0)
                    if dt_lost < 0 or dt_lost > 1.2:
                        continue
                    lx1, ly1, lx2, ly2 = last_bbox
                    lcx, lcy = (lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0
                    lh = max(1.0, float(ly2 - ly1))
                    bw = max(1.0, float(bx2 - bx1))
                    lw = max(1.0, float(lx2 - lx1))
                    dist = ((cx - lcx) ** 2 + (cy - lcy) ** 2) ** 0.5
                    ref_h = max(bh, lh)
                    h_ratio = min(bh, lh) / ref_h
                    aspect_diff = abs((bw / bh) - (lw / lh))
                    if dist <= 0.55 * ref_h and h_ratio >= 0.65 and aspect_diff < 0.20 and dist < best_dist:
                        best_sid = sid
                        best_dist = dist
                stable_id = best_sid if best_sid is not None else raw_id
                self._track_alias[raw_id] = stable_id
                claimed_stable_ids.add(stable_id)

            d.track_id = stable_id
            self._track_last_bbox[stable_id] = tuple(d.bbox)
            self._track_last_seen[stable_id] = t_s

    def _dispatch_evidence_async(
        self,
        frame_copy: Optional[np.ndarray],
        detections_copy: list,
        ev: DedupEvent,
        frame_w: int,
        frame_h: int,
        person_states_copy: Optional[list] = None,
        frame_num: int = 0,
        cooldown_s: Optional[float] = None,
    ):
        """Lưu ảnh đối chứng (Before) & ảnh vi phạm (After) và bắn sự kiện trên background thread."""
        t_start = time.time()
        try:
            # 1. Vẽ bounding box & nhãn nhận diện lên bản sao frame vi phạm giống hệt chế độ offline
            annotated_frame = frame_copy.copy() if frame_copy is not None else None
            if annotated_frame is not None:
                try:
                    pixel_roi = resolve_roi_polygons_for_frame(
                        self.roi_polygons,
                        frame_w,
                        frame_h,
                    )
                    with self._lock:
                        active_rules_ev = default_rule_engine.get_active_rules(self.rule_configs)
                        enabled_cls_ev = default_rule_engine.build_enabled_classes(active_rules_ev)
                    draw_detections(
                        annotated_frame,
                        detections_copy,
                        person_states=person_states_copy,
                        roi_polygons=pixel_roi,
                        enable_no_helmet=self.enable_no_helmet,
                        enable_no_vest=self.enable_no_vest,
                        enabled_classes=enabled_cls_ev,
                    )
                except Exception:
                    annotated_frame = frame_copy

            ev_dir = Path(config.EVIDENCE_DIR).resolve()
            evidence_res = save_evidence(
                annotated_frame,
                detections_copy,
                ev,
                ev_dir,
                raw_frame=frame_copy,
            )
            raw_path = getattr(evidence_res, "raw_path", "")

            if evidence_res.status == "saved":
                owner_uid = getattr(self, "owner_user_id", None)
                owner_sid = getattr(self, "owner_site_id", None) or self.site_id
                if evidence_res.path:
                    register_evidence_owner(
                        Path(evidence_res.path).name,
                        site_id=owner_sid,
                        owner_user_id=owner_uid,
                        managed=self.managed,
                    )
                if evidence_res.reference_path:
                    register_evidence_owner(
                        Path(evidence_res.reference_path).name,
                        site_id=owner_sid,
                        owner_user_id=owner_uid,
                        managed=self.managed,
                    )
                if raw_path:
                    register_evidence_owner(
                        Path(raw_path).name,
                        site_id=owner_sid,
                        owner_user_id=owner_uid,
                        managed=self.managed,
                    )
                _prune_local_evidence_dir(
                    ev_dir,
                    int(getattr(config, "LIVE_MAX_LOCAL_EVIDENCES", 500)),
                )

            local_snapshot_url = (
                f"/api/live/evidence/{Path(evidence_res.path).name}"
                if evidence_res.status == "saved" and evidence_res.path
                else None
            )
            local_ref_url = (
                f"/api/live/evidence/{Path(evidence_res.reference_path).name}"
                if evidence_res.status == "saved" and evidence_res.reference_path
                else None
            )
            local_raw_url = (
                f"/api/live/evidence/{Path(raw_path).name}"
                if evidence_res.status == "saved" and raw_path
                else None
            )
            snapshot_url = local_snapshot_url
            reference_snapshot_url = local_ref_url
            raw_snapshot_url = local_raw_url

            if not self.dispatch_enabled:
                # Chế độ test: giữ nguyên ảnh bằng chứng & ảnh đối chứng cục bộ để hiển thị ngay trên UI
                e2e_latency = round((time.time() - t_start) * 1000.0, 1)
                self._record_violation(
                    ev=ev,
                    snapshot_url=local_snapshot_url,
                    method="disabled",
                    e2e_latency=e2e_latency,
                    reference_snapshot_url=local_ref_url,
                    raw_snapshot_url=local_raw_url,
                    frame_num=frame_num,
                )
                return

            # 2. Upload MinIO nếu khả dụng
            snap_checksum = None
            ref_checksum = None
            raw_checksum = None
            raw_file_size = None
            if evidence_res.status == "saved" and evidence_res.path:
                try:
                    from app.storage.minio_client import upload_snapshot
                    with open(evidence_res.path, "rb") as f:
                        img_bytes = f.read()
                    snap_checksum = hashlib.sha256(img_bytes).hexdigest()
                    try:
                        minio_url = upload_snapshot(
                            image_bytes=img_bytes,
                            site_code=self.site_id,
                            camera_code=ev.camera_id,
                            track_id=ev.person_track_id,
                            suffix=ev.event_id,
                        )
                    except TypeError:
                        minio_url = upload_snapshot(
                            image_bytes=img_bytes,
                            site_code=self.site_id,
                            camera_code=ev.camera_id,
                            track_id=ev.person_track_id,
                        )
                    if minio_url:
                        snapshot_url = minio_url
                except Exception as m_err:
                    logger.debug("[%s] MinIO direct upload skipped: %s", self.camera_id, m_err)

            # 2b. Upload ảnh đối chứng reference nếu có
            if evidence_res.status == "saved" and evidence_res.reference_path:
                try:
                    from app.storage.minio_client import upload_snapshot
                    with open(evidence_res.reference_path, "rb") as f:
                        ref_bytes = f.read()
                    ref_checksum = hashlib.sha256(ref_bytes).hexdigest()
                    try:
                        minio_ref_url = upload_snapshot(
                            image_bytes=ref_bytes,
                            site_code=self.site_id,
                            camera_code=ev.camera_id,
                            track_id=ev.person_track_id,
                            suffix=f"{ev.event_id}_ref",
                        )
                    except TypeError:
                        minio_ref_url = upload_snapshot(
                            image_bytes=ref_bytes,
                            site_code=self.site_id,
                            camera_code=ev.camera_id,
                            track_id=ev.person_track_id,
                            suffix="ref",
                        )
                    if minio_ref_url:
                        reference_snapshot_url = minio_ref_url
                except Exception as m_err:
                    logger.debug("[%s] MinIO ref upload skipped: %s", self.camera_id, m_err)

            # 2c. Upload ảnh gốc sạch raw_frame phục vụ tái huấn luyện YOLO
            if evidence_res.status == "saved" and raw_path:
                try:
                    from app.storage.minio_client import upload_snapshot
                    with open(raw_path, "rb") as f:
                        raw_bytes = f.read()
                    raw_file_size = len(raw_bytes)
                    raw_checksum = hashlib.sha256(raw_bytes).hexdigest()
                    try:
                        minio_raw_url = upload_snapshot(
                            image_bytes=raw_bytes,
                            site_code=self.site_id,
                            camera_code=ev.camera_id,
                            track_id=ev.person_track_id,
                            suffix=f"{ev.event_id}_raw",
                        )
                    except TypeError:
                        minio_raw_url = upload_snapshot(
                            image_bytes=raw_bytes,
                            site_code=self.site_id,
                            camera_code=ev.camera_id,
                            track_id=ev.person_track_id,
                            suffix="raw",
                        )
                    if minio_raw_url:
                        raw_snapshot_url = minio_raw_url
                except Exception as m_err:
                    logger.debug("[%s] MinIO raw upload skipped: %s", self.camera_id, m_err)

            # 3. Fallback sang Edge Gateway HTTP URL cho Contract nếu chưa có MinIO URL
            edge_base = (
                config.BACKEND_BASE_URL.rstrip("/")
                if hasattr(config, "BACKEND_BASE_URL")
                else "http://localhost:8893"
            )
            contract_snap_url = snapshot_url
            if not contract_snap_url or not str(contract_snap_url).startswith(("http://", "https://")):
                filename = Path(evidence_res.path).name if evidence_res.path else f"{ev.event_id}.jpg"
                contract_snap_url = f"{edge_base}/evidences/{self.site_id}/{ev.camera_id}/{filename}"

            contract_ref_url = reference_snapshot_url
            if evidence_res.reference_path and (not contract_ref_url or not str(contract_ref_url).startswith(("http://", "https://"))):
                ref_name = Path(evidence_res.reference_path).name
                contract_ref_url = f"{edge_base}/evidences/{self.site_id}/{ev.camera_id}/{ref_name}"

            contract_raw_url = raw_snapshot_url
            if raw_path and (not contract_raw_url or not str(contract_raw_url).startswith(("http://", "https://"))):
                raw_name = Path(raw_path).name
                contract_raw_url = f"{edge_base}/evidences/{self.site_id}/{ev.camera_id}/{raw_name}"

            # 4. Đóng gói ViolationEvent chuẩn Contract (kèm UUID camera/site & objectKey MinIO nếu có)
            model_name = Path(self.model_path).name
            snap_object_key = _extract_object_key_from_url(contract_snap_url)
            ref_object_key = _extract_object_key_from_url(contract_ref_url) if contract_ref_url else None
            raw_object_key = _extract_object_key_from_url(contract_raw_url) if contract_raw_url else None
            resolved_site_uuid = self.site_id if UUID_RE.match(self.site_id) else None
            resolved_cam_uuid = (
                self.camera_uuid
                if self.camera_uuid and UUID_RE.match(self.camera_uuid)
                else (self.camera_id if UUID_RE.match(self.camera_id) else None)
            )
            with self._lock:
                rule_cfg_match = next(
                    (r for r in self.rule_configs if r.code == normalize_rule_code(ev.violation_type)),
                    None,
                )
                effective_cooldown_s = (
                    float(cooldown_s)
                    if cooldown_s is not None
                    else (
                        float(rule_cfg_match.cooldown_seconds)
                        if rule_cfg_match is not None
                        else float(self.cooldown_s)
                    )
                )
                mv_id_snap = self.model_version_id
                zone_id_snap = self.zone_id if (self.zone_id and UUID_RE.match(self.zone_id)) else None

            contract_event = _build_violation_event(
                ev=ev,
                frame_w=frame_w,
                frame_h=frame_h,
                snapshot_url=contract_snap_url,
                reference_snapshot_url=contract_ref_url,
                raw_snapshot_url=contract_raw_url,
                all_detections=detections_copy,
                model_name=model_name,
                event_id=ev.event_id,
                site_id=resolved_site_uuid,
                camera_id=resolved_cam_uuid,
                site_code=None if resolved_site_uuid else self.site_id,
                object_key=snap_object_key,
                reference_object_key=ref_object_key,
                raw_object_key=raw_object_key,
                checksum=snap_checksum,
                reference_checksum=ref_checksum,
                raw_checksum=raw_checksum,
                raw_file_size=raw_file_size,
                cooldown_s=effective_cooldown_s,
                model_version_id=mv_id_snap,
                zone_id=zone_id_snap,
                rule_config=rule_cfg_match,
            )

            # 5. Dispatch Kafka / HTTP / Offline Buffer
            sync_http_only = not getattr(config, "KAFKA_ENABLED", False)
            method = dispatch_event(contract_event, sync=sync_http_only)
            e2e_latency = round((time.time() - t_start) * 1000.0, 1)
            self._record_violation(
                ev=ev,
                snapshot_url=local_snapshot_url or snapshot_url,
                method=method,
                e2e_latency=e2e_latency,
                reference_snapshot_url=local_ref_url or reference_snapshot_url,
                raw_snapshot_url=local_raw_url or raw_snapshot_url,
                frame_num=frame_num,
            )

            logger.info(
                "[%s] VIOLATION EVENT DISPATCHED: person=#%d, type=%s, via=%s in %.1fms",
                self.camera_id, ev.person_track_id, ev.violation_type, method, e2e_latency,
            )
        except Exception as e:
            logger.error("[%s] Error in background evidence dispatch: %s", self.camera_id, mask_source(str(e)))

    def _run_evidence_task(self, *args, **kwargs) -> None:
        trace_token = set_trace_id(generate_trace_id())
        try:
            self._dispatch_evidence_async(*args, **kwargs)
        finally:
            reset_trace_id(trace_token)
            try:
                self._evidence_semaphore.release()
            except ValueError:
                pass

    def _record_violation(
        self,
        ev: DedupEvent,
        snapshot_url: Optional[str],
        method: str,
        e2e_latency: float,
        reference_snapshot_url: Optional[str] = None,
        raw_snapshot_url: Optional[str] = None,
        frame_num: int = 0,
    ):
        """Ghi nhận vi phạm gần nhất phục vụ API /stats (tối đa 50 bản ghi)."""
        with self._lock:
            self.metrics["e2e_alert_latency_ms"] = e2e_latency
            self._e2e_latencies_ms.append(float(e2e_latency))
            if len(self._e2e_latencies_ms) > 200:
                self._e2e_latencies_ms.pop(0)
            vt_upper = (getattr(ev, "violation_type", "") or "").upper()
            if "VEST" in vt_upper:
                fallback_duration = self.confirmation_duration_vest_s
            elif vt_upper == VIOLATION_RESTRICTED_AREA:
                fallback_duration = self.confirmation_duration_restricted_s
            else:
                fallback_duration = self.confirmation_duration_s
            self.recent_violations.append({
                "event_id": ev.event_id,
                "camera_id": self.camera_id,
                "person_id": ev.person_track_id,
                "canonical_person_id": getattr(ev, "canonical_person_id", ev.person_track_id),
                "violation_type": ev.violation_type,
                "start_t": getattr(ev, "start_t", 0.0),
                "confirmed_t": getattr(ev, "confirmed_t", 0.0),
                "duration_s": getattr(ev, "duration_s", None) or fallback_duration,
                "frame": frame_num,
                "snapshot_url": snapshot_url,
                "reference_snapshot_url": reference_snapshot_url,
                "raw_snapshot_url": raw_snapshot_url,
                "has_reference": bool(reference_snapshot_url),
                "reference_type": getattr(ev, "reference_type", "COMPLIANT"),
                "dispatched_via": method,
                "e2e_alert_latency_ms": e2e_latency,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            if len(self.recent_violations) > 50:
                self.recent_violations.pop(0)

    def _draw_stats_hud(self, frame: np.ndarray):
        """Vẽ thanh thông số thời gian thực (FPS, Latency, Số lượng) lên góc trên màn hình."""
        h, w = frame.shape[:2]
        ai_fps_disp = self.metrics.get("ai_fps_actual") or self.ai_fps
        fps_text = f"FPS: {self.metrics['fps']:.1f}/{self.target_fps:.0f} (AI: {ai_fps_disp:.1f})"
        lat_text = f"Infer: {self.metrics['inference_latency_ms']:.1f}ms | Rule: {self.metrics['rule_latency_ms']:.1f}ms"
        counts_parts = [f"Persons: {self._last_counts.get('person', 0)}"]
        if self.enable_no_helmet:
            counts_parts.append(f"Helmets: {self._last_counts.get('helmet', 0)}")
        if self.enable_no_vest:
            counts_parts.append(f"Vests: {self._last_counts.get('safety_vest', 0)}")
        for extra_cls, extra_cnt in self._last_counts.items():
            if extra_cls not in ("person", "helmet", "safety_vest") and extra_cnt > 0:
                counts_parts.append(f"{extra_cls}: {extra_cnt}")
        counts_text = " | ".join(counts_parts)
        hud_bar_w = min(w - 20, 520)
        cv2.rectangle(frame, (10, 10), (10 + hud_bar_w, 75), (20, 20, 20), -1)
        cv2.rectangle(frame, (10, 10), (10 + hud_bar_w, 75), (70, 70, 70), 1)

        cv2.putText(frame, f"CAM: {self.camera_id} | {fps_text}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, lat_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, counts_text, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 255, 100), 1, cv2.LINE_AA)

    def _process_ai_step(
        self,
        frame_num: int,
        frame: np.ndarray,
        t_frame_s: float,
        detector: Any,
        confirmation: ViolationConfirmation,
        dedup: ViolationDeduplicator,
        ai_fps_window: List[float],
    ):
        """Thực thi 1 bước suy luận AI (YOLO + Association + Safety Rules + Confirmation + Evidence)."""
        frame_h, frame_w = frame.shape[:2]

        # Áp dụng selective reset nếu vừa có hot-reload quy tắc (chỉ xóa streak của rule thay đổi)
        with self._ai_lock:
            pending_resets = set(self._pending_rule_resets)
            self._pending_rule_resets.clear()
        if pending_resets:
            confirmation.reset_rules(pending_resets)

        # Snapshot cấu hình nhất quán cho toàn bộ 1 bước AI (tránh race giữa update_config & dispatch)
        with self._lock:
            conf_snap = float(self.confidence_threshold)
            cooldown_snap = float(self.cooldown_s)
            confirm_helmet_snap = float(self.confirmation_duration_s)
            confirm_vest_snap = float(self.confirmation_duration_vest_s)
            confirm_restricted_snap = float(self.confirmation_duration_restricted_s)
            roi_snap = list(self.roi_polygons)
            rules_snap = list(self.rule_configs)

        active_rules = default_rule_engine.get_active_rules(rules_snap)
        class_conf_map = default_rule_engine.build_class_conf_map(active_rules)
        ppe_specs = default_rule_engine.build_ppe_specs(active_rules)

        # Đồng bộ nóng ngưỡng tin cậy nền (hạ theo ngưỡng person/lớp thấp nhất) & per-rule cooldown
        infer_conf = compute_inference_conf(
            conf_snap,
            config.PERSON_CONFIDENCE_THRESHOLD,
            class_conf_map or None,
        )
        if (_is_mock_detector_cls() or not getattr(detector, "shared_weights", False)) and hasattr(detector, "conf"):
            detector.conf = infer_conf
        dedup.cooldown_s = cooldown_snap
        dedup.cooldown_map = {r.code: r.cooldown_seconds for r in rules_snap}

        # Bước 2a: Detection + Per-Camera Tracking (không dùng persist=True trên shared weights)
        t_infer_start = time.perf_counter()
        if self._multi_model_pipeline is not None:
            raw_detections = self._multi_model_pipeline.run(
                frame,
                primary_conf=infer_conf,
                active_rules=active_rules,
            )
        elif not _is_mock_detector_cls() and isinstance(detector, Detector) and self._per_cam_tracker is not None:
            raw_detections = detector.detect(
                frame,
                tracker=self._per_cam_tracker,
                conf=infer_conf,
            )
        else:
            raw_detections = detector.detect(frame)
        detections = filter_detections_by_confidence(
            raw_detections,
            default_conf=conf_snap,
            class_conf_map=class_conf_map or None,
            person_conf=config.PERSON_CONFIDENCE_THRESHOLD,
        )
        t_infer_end = time.perf_counter()
        infer_ms = (t_infer_end - t_infer_start) * 1000.0
        ai_inference_duration_seconds.labels(
            model_role="multi_model" if self._multi_model_pipeline is not None else "primary"
        ).observe(t_infer_end - t_infer_start)

        # Bước 2b: Ổn định track_id & PPE Association (động theo vùng cơ thể) & Strategy RuleEngine
        t_rule_start = time.perf_counter()
        self._stabilize_person_tracks(detections, t_frame_s)
        associations = associate(detections, ppe_specs=ppe_specs or None)
        pixel_roi = resolve_roi_polygons_for_frame(roi_snap, frame_w, frame_h)
        person_states = evaluate_safety(
            detections=detections,
            associations=associations,
            frame_w=frame_w,
            frame_h=frame_h,
            roi_polygons=pixel_roi,
            rule_configs=rules_snap,
        )

        # Đồng bộ ngưỡng thời gian xác nhận & grace period cho mọi rule (lõi + mở rộng)
        confirmation.duration_s = confirm_helmet_snap
        next_duration_map: Dict[str, float] = {
            VIOLATION_NO_HELMET: confirm_helmet_snap,
            VIOLATION_NO_VEST: confirm_vest_snap,
            VIOLATION_RESTRICTED_AREA: confirm_restricted_snap,
        }
        next_grace_map: Dict[str, float] = {}
        for rc in rules_snap:
            next_duration_map[rc.code] = rc.confirmation_seconds
            if rc.grace_seconds is not None:
                next_grace_map[rc.code] = rc.grace_seconds
        confirmation.duration_map = next_duration_map
        confirmation.grace_period_map = next_grace_map

        # Bảo vệ chuỗi vi phạm & ảnh đối chứng trước hiện tượng che khuất/nhấp nháy ngắn (<1.5s)
        present_pids = {s.person_track_id for s in person_states}
        active_streak_pids = {key[0] for key in confirmation._streaks.keys() if key[0] >= 0}
        person_states_for_conf = list(person_states)
        for pid in active_streak_pids - present_pids:
            dt_miss = t_frame_s - self._track_last_seen.get(pid, -999.0)
            if 0.0 <= dt_miss <= 1.5:
                person_states_for_conf.append(PersonState(pid, STATE_UNKNOWN, reason="transient_miss"))

        # Bước 2c: Temporal Confirmation & Deduplication
        confirmed_list = confirmation.update(t_frame_s, person_states_for_conf, frame=frame, detections=detections)
        deduped_violations = dedup.filter(confirmed_list, detections, t_frame_s)
        t_rule_end = time.perf_counter()
        rule_ms = (t_rule_end - t_rule_start) * 1000.0

        # Đếm số lượng động theo mọi lớp phát hiện (luôn giữ sẵn 3 khóa lõi)
        counts: Dict[str, int] = {"person": 0, "helmet": 0, "safety_vest": 0}
        for d in detections:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1

        # Lưu cache cho luồng hiển thị 25 FPS
        with self._lock:
            self._last_detections = detections
            self._last_person_states = person_states
            self._last_counts = counts
            t_curr = time.time()
            ai_fps_window.append(t_curr)
            while ai_fps_window and t_curr - ai_fps_window[0] > 1.0:
                ai_fps_window.pop(0)
            self._infer_latencies_ms.append(float(infer_ms))
            if len(self._infer_latencies_ms) > 500:
                self._infer_latencies_ms.pop(0)
            now_mono = time.monotonic()
            if self._telemetry_window_start_t is None:
                self._telemetry_window_start_t = now_mono
            elif self._telemetry_paused_at_t is not None:
                self._telemetry_window_start_t += max(0.0, now_mono - self._telemetry_paused_at_t)
                self._telemetry_paused_at_t = None
            self._telemetry_frames_delta += 1
            p95_infer = float(np.percentile(self._infer_latencies_ms, 95))
            self.metrics["ai_fps_actual"] = round(float(len(ai_fps_window)), 1)
            self.metrics["inference_latency_ms"] = round(infer_ms, 1)
            self.metrics["p95_latency_ms"] = round(p95_infer, 2)
            self.metrics["rule_latency_ms"] = round(rule_ms, 1)
            self.metrics["active_persons"] = counts["person"]
            self.metrics["active_violations"] = len([
                ps for ps in person_states if getattr(ps, "violations", None)
            ])
            self.metrics["counts"] = counts

        # Kích hoạt xử lý bằng chứng vi phạm (Before/After) bất đồng bộ nếu có vi phạm mới
        for ev in deduped_violations:
            if not self._evidence_semaphore.acquire(blocking=False):
                logger.warning("[%s] Evidence dispatch queue full; dropping snapshot for track #%s", self.camera_id, ev.person_track_id)
                continue
            frame_snap = frame.copy()
            dets_snap = list(detections)
            states_snap = list(person_states)
            ev_cooldown = dedup.get_cooldown(ev.violation_type)
            try:
                self._evidence_executor.submit(
                    self._run_evidence_task,
                    frame_snap, dets_snap, ev, frame_w, frame_h, states_snap, frame_num, ev_cooldown,
                )
            except Exception:
                try:
                    self._evidence_semaphore.release()
                except ValueError:
                    pass

    def drain_telemetry_batch(
        self,
        default_model_version_id: Optional[str] = None,
    ) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Lấy và reset bộ đếm telemetry định kỳ để đẩy sang Reporting Service (có hỗ trợ rollback khi lỗi mạng)."""
        with self._lock:
            target_cam_uuid = (
                self.camera_uuid
                if self.camera_uuid and UUID_RE.match(self.camera_uuid)
                else (
                    self.camera_id
                    if self.managed and UUID_RE.match(self.camera_id)
                    else None
                )
            )
            if target_cam_uuid is None or self._telemetry_frames_delta <= 0:
                return None

            frames = self._telemetry_frames_delta
            infer_samples = list(self._infer_latencies_ms)
            e2e_samples = list(self._e2e_latencies_ms)
            prev_start_t = self._telemetry_window_start_t
            prev_paused_t = self._telemetry_paused_at_t
            now_t = time.monotonic()

            self._telemetry_frames_delta = 0
            self._infer_latencies_ms.clear()
            self._e2e_latencies_ms.clear()
            self._telemetry_paused_at_t = None
            self._telemetry_window_start_t = now_t

            fallback_latency = float(self.metrics.get("inference_latency_ms") or 1.0)
            resolved_mv_id = self.model_version_id or (
                str(default_model_version_id)
                if default_model_version_id and UUID_RE.match(str(default_model_version_id))
                else None
            )

        if prev_start_t is None:
            elapsed_s = 1.0
        else:
            effective_end_t = prev_paused_t if prev_paused_t is not None else now_t
            elapsed_s = max(0.001, effective_end_t - prev_start_t)
        fps_val = round(max(0.01, min(TELEMETRY_MAX_FPS, frames / elapsed_s)), 2)
        raw_avg_lat = float(np.mean(infer_samples)) if infer_samples else fallback_latency
        avg_lat_val = round(max(0.01, min(TELEMETRY_MAX_LATENCY_MS, raw_avg_lat)), 2)
        raw_p95_lat = float(np.percentile(infer_samples, 95)) if infer_samples else raw_avg_lat
        p95_lat_val = round(max(0.0, min(TELEMETRY_MAX_P95_LATENCY_MS, raw_p95_lat)), 2)
        e2e_val = (
            round(max(0.0, min(TELEMETRY_MAX_E2E_ALERT_LATENCY_MS, float(np.mean(e2e_samples)))), 2)
            if e2e_samples
            else None
        )
        frame_count_val = max(1, min(TELEMETRY_MAX_FRAME_COUNT, int(frames)))
        vn_stat_date = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")

        payload: Dict[str, Any] = {
            "cameraId": target_cam_uuid,
            "statDate": vn_stat_date,
            "fps": fps_val,
            "latencyMs": avg_lat_val,
            "p95LatencyMs": p95_lat_val,
            "frameCount": frame_count_val,
        }
        if resolved_mv_id:
            payload["modelVersionId"] = resolved_mv_id
        if e2e_val is not None:
            payload["e2eAlertLatencyMs"] = e2e_val
            payload["e2eAlertCount"] = len(e2e_samples)

        rollback = {
            "frames": frames,
            "infer_samples": infer_samples,
            "e2e_samples": e2e_samples,
            "start_t": prev_start_t,
        }
        return payload, rollback

    def restore_telemetry_batch(self, rollback: Dict[str, Any]) -> None:
        """Khôi phục bộ đếm telemetry nếu lần gửi sang Reporting Service thất bại."""
        if not isinstance(rollback, dict):
            return
        with self._lock:
            self._telemetry_frames_delta = min(
                TELEMETRY_MAX_FRAME_COUNT,
                self._telemetry_frames_delta + int(rollback.get("frames") or 0),
            )
            infer_restored = list(rollback.get("infer_samples") or [])
            if infer_restored:
                combined_infer = infer_restored + self._infer_latencies_ms
                self._infer_latencies_ms = combined_infer[-500:]
            e2e_restored = list(rollback.get("e2e_samples") or [])
            if e2e_restored:
                combined_e2e = e2e_restored + self._e2e_latencies_ms
                self._e2e_latencies_ms = combined_e2e[-200:]
            old_start = rollback.get("start_t")
            if isinstance(old_start, (int, float)) and (
                self._telemetry_window_start_t is None or old_start < self._telemetry_window_start_t
            ):
                self._telemetry_window_start_t = float(old_start)

    def _reload_auxiliary_pipeline(self, detector: Any) -> None:
        if self._multi_model_pipeline is not None:
            try:
                self._multi_model_pipeline.reset_trackers()
                self._multi_model_pipeline.close()
            except Exception:
                pass
            self._multi_model_pipeline = None

        with self._lock:
            aux_specs_snap = list(self.auxiliary_models)

        if not aux_specs_snap or _is_mock_detector_cls():
            return

        new_pipe = MultiModelPipeline(
            primary_detector=detector,
            aux_specs=aux_specs_snap,
            primary_tracker=self._per_cam_tracker,
            camera_id=self.camera_id,
            device=getattr(detector, "device", config.DEVICE),
            default_imgsz=int(getattr(detector, "imgsz", config.MODEL_IMGSZ)),
        )
        new_pipe.load()
        self._multi_model_pipeline = new_pipe

    def _ai_worker_loop(
        self,
        detector: Any,
        confirmation: ViolationConfirmation,
        dedup: ViolationDeduplicator,
    ):
        """Luồng AI chạy độc lập để không bao giờ làm giảm FPS hiển thị video."""
        ai_fps_window: List[float] = []
        while not self._stop_requested.is_set():
            with self._ai_lock:
                while (
                    not self._stop_requested.is_set()
                    and not self._ai_done
                    and self._pending_ai_item is None
                    and not self._pending_ai_reset
                    and not self._pending_rule_resets
                    and not self._pending_aux_reload
                ):
                    self._ai_cond.wait(timeout=0.1)

                if self._stop_requested.is_set():
                    break
                do_reset = self._pending_ai_reset
                self._pending_ai_reset = False
                do_aux_reload = self._pending_aux_reload
                self._pending_aux_reload = False
                selective_resets = set(self._pending_rule_resets)
                self._pending_rule_resets.clear()
                item = self._pending_ai_item
                self._pending_ai_item = None
                if item is None and not do_aux_reload and self._ai_done:
                    break

            if do_aux_reload:
                try:
                    self._reload_auxiliary_pipeline(detector)
                except Exception as exc:
                    logger.error("[%s] Failed hot-reloading auxiliary models: %s", self.camera_id, mask_source(str(exc)))

            if do_reset:
                try:
                    if self._multi_model_pipeline is not None:
                        self._multi_model_pipeline.reset_trackers()
                    elif self._per_cam_tracker is not None:
                        self._per_cam_tracker.reset()
                    detector.reset_tracker()
                except Exception:
                    pass
                confirmation.reset()
                dedup.on_tracker_reset()
                self._track_alias.clear()
                self._track_last_bbox.clear()
                self._track_last_seen.clear()
            elif selective_resets:
                confirmation.reset_rules(selective_resets)

            if item is not None:
                f_num, f_img, t_s = item
                try:
                    self._process_ai_step(f_num, f_img, t_s, detector, confirmation, dedup, ai_fps_window)
                except Exception as e:
                    logger.error("[%s] Error in AI worker step: %s", self.camera_id, mask_source(str(e)))

    def get_raw_snapshot_jpeg(self, quality: int = 85) -> Optional[bytes]:
        """Trả về ảnh JPEG khung hình gốc (không overlay HUD/ROI) mới nhất của phiên."""
        with self._lock:
            raw = self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None
        if raw is None or raw.size == 0:
            return None
        safe_q = max(40, min(95, int(quality)))
        ok, buf = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, safe_q])
        return buf.tobytes() if ok else None

    def _encode_and_publish_frame(self, raw_frame: np.ndarray, fps_window: List[float]) -> None:
        """Vẽ overlay (bbox mới nhất + ROI + HUD), nén JPEG và phát tới mọi client MJPEG (bỏ qua encode khi không có viewer)."""
        if self.active_viewers <= 0:
            with self._lock:
                t_curr = time.time()
                fps_window.append(t_curr)
                while fps_window and t_curr - fps_window[0] > 1.0:
                    fps_window.pop(0)
                self.metrics["fps"] = round(float(len(fps_window)), 1)
            return

        with self._lock:
            detections = self._last_detections
            person_states = self._last_person_states
            enable_roi = bool(self.enable_restricted_area)
            roi_snap = list(self.roi_polygons) if enable_roi else []
            active_rules_draw = default_rule_engine.get_active_rules(self.rule_configs)
            enabled_classes_draw = default_rule_engine.build_enabled_classes(active_rules_draw)

        draw_frame = raw_frame.copy()
        frame_h, frame_w = raw_frame.shape[:2]
        pixel_roi = resolve_roi_polygons_for_frame(roi_snap, frame_w, frame_h) if enable_roi else []
        draw_detections(
            draw_frame,
            detections,
            person_states=person_states,
            roi_polygons=pixel_roi,
            enable_no_helmet=self.enable_no_helmet,
            enable_no_vest=self.enable_no_vest,
            enabled_classes=enabled_classes_draw,
        )
        if self.draw_hud:
            self._draw_stats_hud(draw_frame)

        ret, jpeg = cv2.imencode(".jpg", draw_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            jpeg_bytes = jpeg.tobytes()
            with self._lock:
                self.latest_jpeg_bytes = jpeg_bytes
                self._jpeg_seq += 1
                t_curr = time.time()
                fps_window.append(t_curr)
                while fps_window and t_curr - fps_window[0] > 1.0:
                    fps_window.pop(0)
                self.metrics["fps"] = round(float(len(fps_window)), 1)
                self._frame_condition.notify_all()

    def _push_status_splash(self, title: str, subtitle: str) -> None:
        jpeg_bytes = _make_splash_jpeg(title, subtitle)
        if not jpeg_bytes:
            return
        with self._lock:
            self.latest_jpeg_bytes = jpeg_bytes
            self._jpeg_seq += 1
            self._frame_condition.notify_all()

    @staticmethod
    def _is_live_cctv_source(source: Any, original_source: Any = None) -> bool:
        if isinstance(source, int):
            return True
        for candidate in (source, original_source):
            s = str(candidate or "").strip().lower()
            if s.startswith(("rtsp://", "rtsps://")):
                return True
            if s.startswith(("http://", "https://")) and not is_youtube_url(s):
                if ".m3u8" in s or "stream" in s or "mjpeg" in s:
                    return True
        return False

    def _stop_ai_worker(self) -> None:
        with self._ai_lock:
            self._ai_done = True
            self._ai_cond.notify_all()
        if self._ai_thread and self._ai_thread.is_alive():
            self._ai_thread.join(timeout=1.5)
        self._ai_thread = None

    def _run_loop(self):
        """Vòng lặp chính 24/7: Mở nguồn -> Pacing mượt mà -> AI bất đồng bộ -> Tự reconnect / loop."""
        logger.info("[%s] Opening video source: %s", self.camera_id, mask_source(self.source))
        confirmation = ViolationConfirmation(
            duration_s=self.confirmation_duration_s,
            duration_map={
                VIOLATION_NO_HELMET: self.confirmation_duration_s,
                VIOLATION_NO_VEST: self.confirmation_duration_vest_s,
                VIOLATION_RESTRICTED_AREA: self.confirmation_duration_restricted_s,
            },
        )
        dedup = ViolationDeduplicator(camera_id=self.camera_id, cooldown_s=self.cooldown_s)
        run_ai_inline = _is_mock_detector_cls()
        ai_fps_window: List[float] = []
        fps_window: List[float] = []
        cut_detector = SceneCutDetector() if self.enable_scene_cut else None

        reconnect_attempt = 0
        fatal_error = False
        loop_time_offset_s = 0.0
        last_t_frame_s = 0.0

        try:
            while not self._stop_requested.is_set() and not self._closed.is_set():
                with self._lock:
                    current_source = self.source
                    trusted_media = self.trusted_internal_media
                try:
                    if trusted_media:
                        reader = VideoReader(current_source, trusted_internal_media=True)
                    else:
                        reader = VideoReader(current_source)
                except VideoSourceError as e:
                    masked_err = mask_source(str(e))
                    self.error_message = masked_err
                    logger.error("[%s] Failed to open video reader: %s", self.camera_id, masked_err)
                    if not self.auto_reconnect:
                        fatal_error = True
                        self.status = "error"
                        break
                    reconnect_attempt += 1
                    self.reconnect_count += 1
                    self.metrics["reconnect_count"] = self.reconnect_count
                    self.status = "reconnecting"
                    with self._lock:
                        if self._telemetry_paused_at_t is None and self._telemetry_window_start_t is not None:
                            self._telemetry_paused_at_t = time.monotonic()
                    delay = min(RECONNECT_MAX_DELAY_S, RECONNECT_BASE_DELAY_S * (2 ** min(reconnect_attempt - 1, 5)))
                    self._push_status_splash(
                        f"CAM: {self.camera_id} - MAT KET NOI",
                        f"Thu ket noi lai sau {int(delay)}s (lan {self.reconnect_count})...",
                    )
                    self._stop_requested.wait(delay)
                    continue

                detector: Any = None
                detector_lock: Optional[threading.Lock] = None
                try:
                    if run_ai_inline:
                        detector, detector_lock = _acquire_detector(
                            model_path=self.model_path,
                            conf=self.confidence_threshold,
                            device=config.DEVICE,
                            imgsz=config.MODEL_IMGSZ,
                        )
                        self._per_cam_tracker = None
                        self._multi_model_pipeline = None
                    else:
                        detector = Detector(
                            model_path=self.model_path,
                            conf=self.confidence_threshold,
                            device=config.DEVICE,
                            imgsz=config.MODEL_IMGSZ,
                            track=False,
                            shared_weights=True,
                            camera_id=self.camera_id,
                        ).load()
                        self._per_cam_tracker = PerCameraByteTracker(
                            camera_id=self.camera_id,
                            frame_rate=int(round(self.ai_fps)),
                        )
                        with self._lock:
                            aux_specs_snap = list(self.auxiliary_models)
                        if aux_specs_snap:
                            self._multi_model_pipeline = MultiModelPipeline(
                                primary_detector=detector,
                                aux_specs=aux_specs_snap,
                                primary_tracker=self._per_cam_tracker,
                                camera_id=self.camera_id,
                                device=detector.device,
                                default_imgsz=detector.imgsz,
                            ).load()
                        else:
                            self._multi_model_pipeline = None
                except DetectorError as e:
                    if self._multi_model_pipeline is not None:
                        try:
                            self._multi_model_pipeline.close()
                        except Exception:
                            pass
                        self._multi_model_pipeline = None
                    if not run_ai_inline and detector is not None and hasattr(detector, "close"):
                        try:
                            detector.close()
                        except Exception:
                            pass
                    if detector_lock is not None:
                        try:
                            detector_lock.release()
                        except Exception:
                            pass
                    self._per_cam_tracker = None
                    reader.release()
                    self.status = "error"
                    fatal_error = True
                    self.error_message = mask_source(str(e))
                    logger.error("[%s] Failed to load detector: %s", self.camera_id, mask_source(str(e)))
                    break

                reconnect_attempt = 0
                self.error_message = None
                self.status = "running"
                logger.info("[%s] LiveStreamSession started running successfully", self.camera_id)

                if not run_ai_inline:
                    self._ai_done = False
                    self._pending_ai_item = None
                    self._ai_thread = threading.Thread(
                        target=self._ai_worker_loop,
                        args=(detector, confirmation, dedup),
                        name=f"live-ai-{self.camera_id}",
                        daemon=True,
                    )
                    self._ai_thread.start()

                orig_src = getattr(reader, "original_source", self.source)
                is_live_cctv = self._is_live_cctv_source(self.source, orig_src)
                needs_pacing = not is_live_cctv
                last_ai_submit_t = 0.0
                last_frame_tick = time.perf_counter()
                live_stream_start_mono: Optional[float] = None
                video_elapsed_s = 0.0

                try:
                    with reader:
                        for frame_num, frame in reader:
                            if self._stop_requested.is_set():
                                break

                            self.frame_number += 1
                            self.last_frame_at = time.time()

                            raw_fps = float(getattr(reader, "fps", 0.0) or 0.0)
                            reader_fps = raw_fps if 0.0 < raw_fps <= 240.0 else 25.0
                            eff_fps = self.target_fps if needs_pacing else reader_fps
                            if not is_live_cctv and frame_num > 1:
                                video_elapsed_s += 1.0 / max(1.0, eff_fps)

                            if needs_pacing and frame_num > 1:
                                expected_interval = 1.0 / self.target_fps
                                elapsed_since_last = time.perf_counter() - last_frame_tick
                                if elapsed_since_last < expected_interval:
                                    time.sleep(expected_interval - elapsed_since_last)
                            last_frame_tick = time.perf_counter()

                            is_cut = False
                            if self.enable_scene_cut and cut_detector is None:
                                cut_detector = SceneCutDetector()
                            elif not self.enable_scene_cut and cut_detector is not None:
                                cut_detector = None
                            if cut_detector is not None and cut_detector.check(frame):
                                is_cut = True
                                logger.info("[%s] Scene cut detected at frame %d, resetting tracker & confirmation", self.camera_id, frame_num)
                                if run_ai_inline:
                                    try:
                                        detector.reset_tracker()
                                    except Exception:
                                        pass
                                    confirmation.reset()
                                    dedup.on_tracker_reset()
                                    self._track_alias.clear()
                                    self._track_last_bbox.clear()
                                    self._track_last_seen.clear()
                                else:
                                    with self._ai_lock:
                                        self._pending_ai_reset = True
                                        self._pending_ai_item = None
                                        self._ai_cond.notify()
                                with self._lock:
                                    self._last_detections = []
                                    self._last_person_states = []
                                    self._last_counts = {"person": 0, "helmet": 0, "safety_vest": 0}

                            if frame_num == 1 and not run_ai_inline:
                                with self._lock:
                                    self._latest_raw_frame = frame
                                self._encode_and_publish_frame(frame, fps_window)

                            now_perf = time.perf_counter()
                            ai_interval = 1.0 / self.ai_fps
                            should_run_ai = (frame_num == 1) or is_cut or (now_perf - last_ai_submit_t >= ai_interval - 0.003)

                            if should_run_ai:
                                last_ai_submit_t = now_perf
                                if is_live_cctv:
                                    # RTSP/FFmpeg có thể báo CAP_PROP_FPS=90000 (RTP clock rate),
                                    # nên luồng trực tiếp bắt buộc dùng đồng hồ monotonic thực tế.
                                    if live_stream_start_mono is None:
                                        live_stream_start_mono = time.monotonic()
                                    t_frame_s = round(
                                        loop_time_offset_s + max(0.0, time.monotonic() - live_stream_start_mono),
                                        3,
                                    )
                                else:
                                    t_frame_s = round(loop_time_offset_s + video_elapsed_s, 3)
                                last_t_frame_s = max(last_t_frame_s, t_frame_s)
                                if run_ai_inline:
                                    self._process_ai_step(
                                        frame_num, frame, t_frame_s, detector, confirmation, dedup, ai_fps_window
                                    )
                                else:
                                    with self._ai_lock:
                                        self._pending_ai_item = (frame_num, frame.copy(), t_frame_s)
                                        self._ai_cond.notify()

                            with self._lock:
                                self._latest_raw_frame = frame
                            self._encode_and_publish_frame(frame, fps_window)
                finally:
                    self._stop_ai_worker()
                    if self._multi_model_pipeline is not None:
                        try:
                            self._multi_model_pipeline.reset_trackers()
                            self._multi_model_pipeline.close()
                        except Exception:
                            pass
                        self._multi_model_pipeline = None
                    if self._per_cam_tracker is not None:
                        try:
                            self._per_cam_tracker.reset()
                        except Exception:
                            pass
                        self._per_cam_tracker = None
                    if not run_ai_inline and hasattr(detector, "close"):
                        try:
                            detector.close()
                        except Exception:
                            pass
                    if detector_lock is not None:
                        try:
                            detector.reset_tracker()
                        except Exception:
                            pass
                        detector_lock.release()

                if self._stop_requested.is_set():
                    break

                # Quyết định tiếp tục vòng đời 24/7 khi stream rớt hoặc video EOF
                confirmation.reset()
                dedup.on_tracker_reset()
                self._track_alias.clear()
                self._track_last_bbox.clear()
                self._track_last_seen.clear()

                if not is_live_cctv and self.loop_on_eof:
                    loop_time_offset_s = round(
                        last_t_frame_s + (1.0 / max(1.0, self.target_fps)),
                        3,
                    )
                    logger.info(
                        "[%s] Video EOF reached, restarting 24/7 loop (offset=%.3fs)",
                        self.camera_id,
                        loop_time_offset_s,
                    )
                    self._stop_requested.wait(0.2)
                    continue

                if is_live_cctv and live_stream_start_mono is not None:
                    loop_time_offset_s = round(
                        max(
                            last_t_frame_s + (1.0 / max(1.0, self.ai_fps)),
                            loop_time_offset_s + max(0.0, time.monotonic() - live_stream_start_mono),
                        ),
                        3,
                    )
                    live_stream_start_mono = None

                if self.auto_reconnect:
                    reconnect_attempt += 1
                    self.reconnect_count += 1
                    self.metrics["reconnect_count"] = self.reconnect_count
                    self.status = "reconnecting"
                    with self._lock:
                        if self._telemetry_paused_at_t is None and self._telemetry_window_start_t is not None:
                            self._telemetry_paused_at_t = time.monotonic()
                    delay = min(RECONNECT_MAX_DELAY_S, RECONNECT_BASE_DELAY_S * (2 ** min(reconnect_attempt - 1, 5)))
                    logger.warning(
                        "[%s] Stream ended unexpectedly, reconnecting in %.1fs (attempt %d)",
                        self.camera_id, delay, self.reconnect_count,
                    )
                    self._push_status_splash(
                        f"CAM: {self.camera_id} - DANG KET NOI LAI...",
                        f"Thu lai sau {int(delay)}s (lan {self.reconnect_count})...",
                    )
                    self._stop_requested.wait(delay)
                    continue

                break

        except Exception as e:
            fatal_error = True
            self.status = "error"
            self.error_message = mask_source(f"{type(e).__name__}: {e}")
            logger.error(
                "[%s] Unhandled exception in live loop: %s\n%s",
                self.camera_id,
                mask_source(str(e)),
                mask_source(traceback.format_exc()),
            )
        finally:
            self._stop_ai_worker()
            self._shutdown_evidence_executor()
            if not fatal_error:
                self.status = "stopped"
            self._closed.set()
            if self._ended_at is None:
                self._ended_at = time.time()
            with self._lock:
                self._latest_raw_frame = None
                self._frame_condition.notify_all()
            logger.info("[%s] Live loop finished", self.camera_id)

    def generate_mjpeg(self):
        """Generator trả về chuỗi multipart/x-mixed-replace cho StreamingResponse."""
        acquired = self.acquire_viewer(max_viewers=None)
        if not acquired:
            return
        last_yielded_seq = -1
        try:
            while not self._stop_requested.is_set() and not self._closed.is_set():
                with self._lock:
                    # Đợi frame mới sẵn sàng (bao gồm cả lúc reconnecting 24/7)
                    while (
                        not self._stop_requested.is_set()
                        and not self._closed.is_set()
                        and self.status in ("initializing", "running", "reconnecting")
                        and (self.latest_jpeg_bytes is None or self._jpeg_seq == last_yielded_seq)
                    ):
                        self._frame_condition.wait(timeout=0.2)

                    if self._stop_requested.is_set() or self._closed.is_set() or self.status in ("stopped", "error"):
                        break

                    jpeg_data = self.latest_jpeg_bytes
                    last_yielded_seq = self._jpeg_seq

                if jpeg_data:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg_data + b"\r\n"
                    )
        finally:
            self.release_viewer()

    async def generate_mjpeg_async(
        self,
        request: Any = None,
        *,
        token_exp: Optional[float] = None,
        slot_acquired: bool = False,
        on_release: Optional[Any] = None,
    ):
        """Async MJPEG generator tự phát hiện client ngắt kết nối và hết hạn JWT để nhả slot."""
        owns_slot = slot_acquired or self.acquire_viewer(max_viewers=None)
        if not owns_slot:
            return
        last_yielded_seq = -1
        try:
            while not self._stop_requested.is_set() and not self._closed.is_set():
                if token_exp is not None and time.time() >= float(token_exp):
                    break
                if request is not None:
                    try:
                        if await request.is_disconnected():
                            break
                    except Exception:
                        break

                jpeg_data = None
                should_stop = False
                with self._lock:
                    if (
                        self._stop_requested.is_set()
                        or self._closed.is_set()
                        or self.status in ("stopped", "error")
                    ):
                        should_stop = True
                    elif self.latest_jpeg_bytes is not None and self._jpeg_seq != last_yielded_seq:
                        jpeg_data = self.latest_jpeg_bytes
                        last_yielded_seq = self._jpeg_seq

                if should_stop:
                    break
                if jpeg_data:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg_data + b"\r\n"
                    )
                    await asyncio.sleep(0.01)
                else:
                    await asyncio.sleep(0.04)
        finally:
            if callable(on_release):
                on_release()
            else:
                self.release_viewer()


_EVIDENCE_OWNERS_LOCK = threading.Lock()
_EVIDENCE_OWNERS: "OrderedDict[str, tuple[Optional[str], Optional[str], bool]]" = OrderedDict()
_MAX_TRACKED_EVIDENCES = 5000


def register_evidence_owner(
    filename: str,
    site_id: Optional[str],
    owner_user_id: Optional[str] = None,
    managed: bool = False,
) -> None:
    if not filename:
        return
    with _EVIDENCE_OWNERS_LOCK:
        if filename in _EVIDENCE_OWNERS:
            _EVIDENCE_OWNERS.move_to_end(filename)
        _EVIDENCE_OWNERS[filename] = (site_id, owner_user_id, bool(managed))
        while len(_EVIDENCE_OWNERS) > _MAX_TRACKED_EVIDENCES:
            _EVIDENCE_OWNERS.popitem(last=False)


def get_evidence_owner(filename: str) -> Optional[tuple[Optional[str], Optional[str], bool]]:
    if not filename:
        return None
    with _EVIDENCE_OWNERS_LOCK:
        return _EVIDENCE_OWNERS.get(filename)


def _prune_local_evidence_dir(ev_dir: Path, max_files: int) -> None:
    if max_files <= 0 or not ev_dir.is_dir():
        return
    try:
        files = [p for p in ev_dir.glob("*.jpg") if p.is_file()]
        if len(files) <= max_files:
            return
        files.sort(key=lambda p: p.stat().st_mtime)
        for old_file in files[: len(files) - max_files]:
            try:
                old_file.unlink()
            except OSError:
                pass
    except Exception:
        pass


class LiveEngineManager:
    """Quản lý tập trung các phiên LiveStreamSession theo camera_id (hỗ trợ giới hạn động)."""

    def __init__(self, max_sessions: int = DEFAULT_MAX_LIVE_SESSIONS):
        self._sessions: Dict[str, LiveStreamSession] = {}
        self._lock = threading.Lock()
        self.max_sessions = max(1, int(max_sessions))
        self._telemetry_flush_callback = None
        _set_detector_pool_cap(self.max_sessions)

    def set_telemetry_flush_callback(self, callback) -> None:
        self._telemetry_flush_callback = callback

    def _flush_session_telemetry(self, session: Optional[LiveStreamSession]) -> None:
        cb = self._telemetry_flush_callback
        if session is not None and callable(cb):
            try:
                cb(session)
            except Exception as exc:
                logger.debug("[%s] Pre-stop telemetry flush skipped: %s", getattr(session, "camera_id", "?"), exc)

    @staticmethod
    def register_evidence(
        filename: str,
        site_id: Optional[str],
        owner_user_id: Optional[str] = None,
        managed: bool = False,
    ) -> None:
        register_evidence_owner(filename, site_id=site_id, owner_user_id=owner_user_id, managed=managed)

    @staticmethod
    def get_evidence_owner(filename: str) -> Optional[tuple[Optional[str], Optional[str], bool]]:
        return get_evidence_owner(filename)

    def set_max_sessions(self, new_limit: int) -> int:
        clamped = max(1, min(256, int(new_limit)))
        with self._lock:
            self.max_sessions = clamped
        _set_detector_pool_cap(clamped)
        return clamped

    def get_max_sessions(self) -> int:
        with self._lock:
            return self.max_sessions

    def get_session(self, camera_id: str) -> Optional[LiveStreamSession]:
        with self._lock:
            return self._sessions.get(str(camera_id))

    def iter_sessions(self) -> List[LiveStreamSession]:
        with self._lock:
            return list(self._sessions.values())

    def prune_stale_sessions(self, ttl_s: Optional[float] = None) -> int:
        ttl = (
            max(0.0, float(ttl_s))
            if ttl_s is not None
            else max(10.0, float(getattr(config, "LIVE_STALE_SESSION_TTL_S", 300.0)))
        )
        now = time.time()
        removed = 0
        with self._lock:
            stale_ids = []
            for cid, s in self._sessions.items():
                ended_at = getattr(s, "_ended_at", None)
                if (
                    s.status in ("stopped", "error")
                    and isinstance(ended_at, (int, float))
                    and (now - float(ended_at)) >= ttl
                ):
                    stale_ids.append(cid)
            for cid in stale_ids:
                self._sessions.pop(cid, None)
                removed += 1
        return removed

    def start_session(
        self,
        camera_id: str,
        source: Any,
        site_id: Optional[str] = None,
        zone_id: Optional[str] = None,
        camera_uuid: Optional[str] = None,
        model_path: Optional[str] = None,
        model_version_id: Optional[str] = None,
        model_override: bool = False,
        model_capabilities: Optional[Dict[str, Any]] = None,
        target_fps: float = 25.0,
        ai_fps: float = 15.0,
        roi_polygons: Optional[List[Any]] = None,
        confirmation_duration_s: float = 2.0,
        confirmation_duration_vest_s: Optional[float] = None,
        confirmation_duration_restricted_s: Optional[float] = None,
        cooldown_s: Optional[float] = None,
        confidence_threshold: Optional[float] = None,
        enable_no_helmet: bool = True,
        enable_no_vest: bool = True,
        enable_restricted_area: bool = True,
        rule_configs: Optional[List[EffectiveRuleConfig]] = None,
        config_version: int = 1,
        enable_scene_cut: bool = True,
        dispatch_enabled: bool = True,
        auto_reconnect: bool = False,
        loop_on_eof: bool = False,
        managed: bool = False,
        logical_source: Optional[str] = None,
        trusted_internal_media: bool = False,
        owner_user_id: Optional[str] = None,
        owner_site_id: Optional[str] = None,
        auxiliary_models: Optional[List[Any]] = None,
    ) -> LiveStreamSession:
        camera_id = _validate_safe_id(camera_id, "camera_id")
        self.prune_stale_sessions()
        session_to_stop: Optional[LiveStreamSession] = None

        with self._lock:
            existing = self._sessions.get(camera_id)
            if existing and existing.status in ("running", "initializing", "reconnecting"):
                model_changed = bool(
                    model_path
                    and _normalize_model_path(model_path) != _normalize_model_path(existing.model_path)
                )
                same_source = existing.source == source or (
                    bool(logical_source)
                    and getattr(existing, "logical_source", None) == logical_source
                )
                # Cập nhật cấu hình nếu cùng source, site/camera và model không đổi
                if not model_changed and same_source and (site_id is None or existing.site_id == site_id):
                    if source != existing.source or bool(trusted_internal_media) != bool(getattr(existing, "trusted_internal_media", False)):
                        with existing._lock:
                            existing.source = source
                            existing.trusted_internal_media = bool(trusted_internal_media)
                    existing.update_config(
                        target_fps=target_fps,
                        ai_fps=ai_fps,
                        roi_polygons=roi_polygons,
                        enable_no_helmet=enable_no_helmet,
                        enable_no_vest=enable_no_vest,
                        enable_restricted_area=enable_restricted_area,
                        enable_scene_cut=enable_scene_cut,
                        confirmation_duration_s=confirmation_duration_s,
                        confirmation_duration_vest_s=confirmation_duration_vest_s,
                        confirmation_duration_restricted_s=confirmation_duration_restricted_s,
                        cooldown_s=cooldown_s,
                        confidence_threshold=confidence_threshold,
                        dispatch_enabled=dispatch_enabled,
                        auto_reconnect=auto_reconnect,
                        loop_on_eof=loop_on_eof,
                        rule_configs=rule_configs,
                        config_version=config_version,
                        zone_id=zone_id,
                        model_override=model_override,
                        model_capabilities=model_capabilities,
                        auxiliary_models=auxiliary_models,
                    )
                    if camera_uuid:
                        existing.camera_uuid = _validate_safe_id(camera_uuid, "camera_uuid")
                    if model_version_id and UUID_RE.match(str(model_version_id)):
                        existing.model_version_id = str(model_version_id)
                    existing.managed = bool(managed)
                    if owner_user_id is not None:
                        existing.owner_user_id = owner_user_id
                    if owner_site_id is not None:
                        existing.owner_site_id = owner_site_id
                    return existing
                # Giới hạn số phiên đang hoạt động (không tính phiên của chính camera này)
                active = sum(
                    1 for cid, s in self._sessions.items()
                    if cid != camera_id and s.status not in ("stopped", "error")
                )
                if active >= self.max_sessions:
                    raise LiveSessionLimitError(
                        f"Đã đạt giới hạn {self.max_sessions} phiên live đồng thời"
                    )
                # Đổi source hoặc model weights mới -> tách khỏi map để dừng ngoài self._lock
                session_to_stop = self._sessions.pop(camera_id, None)
            else:
                active = sum(
                    1 for cid, s in self._sessions.items()
                    if cid != camera_id and s.status not in ("stopped", "error")
                )
                if active >= self.max_sessions:
                    raise LiveSessionLimitError(
                        f"Đã đạt giới hạn {self.max_sessions} phiên live đồng thời"
                    )

        if session_to_stop is not None:
            self._flush_session_telemetry(session_to_stop)
            session_to_stop.stop()

        session = LiveStreamSession(
            camera_id=camera_id,
            source=source,
            site_id=site_id,
            zone_id=zone_id,
            camera_uuid=camera_uuid,
            model_path=model_path,
            model_version_id=model_version_id,
            model_override=model_override,
            model_capabilities=model_capabilities,
            target_fps=target_fps,
            ai_fps=ai_fps,
            roi_polygons=roi_polygons,
            confirmation_duration_s=confirmation_duration_s,
            confirmation_duration_vest_s=confirmation_duration_vest_s,
            confirmation_duration_restricted_s=confirmation_duration_restricted_s,
            cooldown_s=cooldown_s if cooldown_s is not None else config.COOLDOWN_DURATION_S,
            confidence_threshold=confidence_threshold,
            enable_no_helmet=enable_no_helmet,
            enable_no_vest=enable_no_vest,
            enable_restricted_area=enable_restricted_area,
            rule_configs=rule_configs,
            config_version=config_version,
            enable_scene_cut=enable_scene_cut,
            dispatch_enabled=dispatch_enabled,
            auto_reconnect=auto_reconnect,
            loop_on_eof=loop_on_eof,
            managed=managed,
            logical_source=logical_source,
            trusted_internal_media=trusted_internal_media,
            owner_user_id=owner_user_id,
            owner_site_id=owner_site_id,
            auxiliary_models=auxiliary_models,
        )

        concurrent_old: Optional[LiveStreamSession] = None
        with self._lock:
            active = sum(
                1 for cid, s in self._sessions.items()
                if cid != camera_id and s.status not in ("stopped", "error")
            )
            if active >= self.max_sessions:
                raise LiveSessionLimitError(
                    f"Đã đạt giới hạn {self.max_sessions} phiên live đồng thời"
                )
            concurrent_old = self._sessions.pop(camera_id, None)
            self._sessions[camera_id] = session

        if concurrent_old is not None:
            concurrent_old.stop()

        session.start()
        return session

    def stop_session(self, camera_id: str) -> bool:
        camera_id = str(camera_id)
        with self._lock:
            session = self._sessions.pop(camera_id, None)
        if session:
            self._flush_session_telemetry(session)
            session.stop()
            return True
        return False

    def list_sessions(self, redact_model_path: bool = False) -> List[Dict[str, Any]]:
        self.prune_stale_sessions()
        with self._lock:
            return [
                {
                    "camera_id": cid,
                    "camera_uuid": s.camera_uuid,
                    "site_id": s.site_id,
                    "status": s.status,
                    "managed": s.managed,
                    "model_path": (
                        Path(s.model_path).name
                        if redact_model_path and s.model_path
                        else s.model_path
                    ),
                    "model_version_id": s.model_version_id,
                    "reconnect_count": s.reconnect_count,
                    "dispatch_enabled": s.dispatch_enabled,
                    "target_fps": s.target_fps,
                    "ai_fps": s.ai_fps,
                    "active_viewers": s.active_viewers,
                    "source": mask_source(s.source),
                    "metrics": s.get_stats_snapshot()["metrics"],
                    "error": s.error_message,
                }
                for cid, s in self._sessions.items()
            ]

    def stop_all(self):
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        threads: List[threading.Thread] = []
        for s in sessions:
            def _stop_one(sess: LiveStreamSession = s) -> None:
                self._flush_session_telemetry(sess)
                sess.stop()
            t = threading.Thread(target=_stop_one, daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=4.0)


# Instance singleton dùng chung toàn service
live_engine_manager = LiveEngineManager()
