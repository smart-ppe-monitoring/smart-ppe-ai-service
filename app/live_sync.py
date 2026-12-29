"""
Bộ đồng bộ Camera ONLINE 24/7 & Cấu hình động cho AI Live Engine.

Tự động:
1. Đọc cấu hình động `ai.live_max_sessions` từ Identity Service SystemConfig.
2. Truy vấn danh sách camera ONLINE (kèm RTSP URL gốc & ROI polygon) từ Camera Service qua M2M internal token.
3. Khởi động / cập nhật / dừng các phiên LiveStreamSession tương ứng 24/7.
4. Flush SQLite offline buffer khi Incident Service sẵn sàng.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from app import config
from app.cluster.sharding import WorkerClusterCoordinator
from app.constants import EVENT_AI_MODEL_DEPLOYED
from app.clients.backend_client import (
    SafetyRulesConfig,
    check_internal_camera_exists_sync,
    fetch_dynamic_live_max_sessions_sync,
    fetch_effective_rules_sync,
    fetch_internal_active_model_version_sync,
    fetch_internal_active_streams_sync,
    fetch_rule_catalog_sync,
    parse_camera_media_file_id,
    push_ai_performance_telemetry_sync,
    resolve_media_video_presigned_url_sync,
)
from app.detection.adapter import set_dynamic_label_aliases
from app.events import flush_offline_buffer
from app.events.hot_reload_subscriber import HotReloadSubscriber
from app.events.offline_buffer import pending_count
from app.rules.catalog import rule_catalog_registry
from app.live_engine import (
    LiveEngineManager,
    LiveSessionLimitError,
    MAX_ROI_POLYGONS,
    UUID_RE,
    _normalize_model_path,
    evict_unused_detectors,
    live_engine_manager,
    preload_detector,
)
from app.video.stream_security import validate_stream_url_safety
from app.video.video_reader import mask_source

logger = logging.getLogger("live_sync")


def _extract_xy(pt: Any) -> Optional[tuple[float, float]]:
    try:
        if isinstance(pt, dict) and "x" in pt and "y" in pt:
            return float(pt["x"]), float(pt["y"])
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            return float(pt[0]), float(pt[1])
    except (TypeError, ValueError):
        return None
    return None


def _polygon_area(pts: Any) -> float:
    if not isinstance(pts, list) or len(pts) < 3:
        return 0.0
    coords: list[tuple[float, float]] = []
    for pt in pts:
        xy = _extract_xy(pt)
        if xy is None:
            return 0.0
        coords.append(xy)
    area2 = 0.0
    n = len(coords)
    for i in range(n):
        x1, y1 = coords[i]
        x2, y2 = coords[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) * 0.5


def _is_valid_polygon(pts: Any) -> bool:
    return isinstance(pts, list) and len(pts) >= 3 and _polygon_area(pts) > 1e-6


def _polygon_signature(pts: Any) -> Optional[tuple[tuple[float, float], ...]]:
    if not isinstance(pts, list):
        return None
    sig: list[tuple[float, float]] = []
    for pt in pts:
        xy = _extract_xy(pt)
        if xy is None:
            return None
        sig.append((round(xy[0], 4), round(xy[1], 4)))
    return tuple(sig) if sig else None


def _normalize_polygon_list(raw: Any) -> List[Any]:
    if not raw or not isinstance(raw, list):
        return []
    if len(raw) >= 3 and isinstance(raw[0], dict) and "x" in raw[0]:
        return [raw] if _is_valid_polygon(raw) else []
    polygons: List[Any] = []
    for item in raw:
        if _is_valid_polygon(item):
            polygons.append(item)
        elif isinstance(item, dict):
            if item.get("enabled") is False:
                continue
            status = item.get("status")
            if isinstance(status, str) and status.strip() and status.strip().upper() != "ACTIVE":
                continue
            pts = (
                item.get("boundary")
                or item.get("polygon")
                or item.get("points")
                or item.get("coordinates")
                or item.get("vertices")
            )
            if _is_valid_polygon(pts):
                polygons.append(pts)
    return polygons


def _extract_inactive_area_ids(extra_restricted_areas: Optional[List[Any]]) -> set[str]:
    """Thu thập ID các vùng cấm đã bị vô hiệu hóa ở cấp Site để lọc khỏi ROI của từng camera."""
    inactive_ids: set[str] = set()
    if not extra_restricted_areas:
        return inactive_ids
    for item in extra_restricted_areas:
        if not isinstance(item, dict):
            continue
        area_id = item.get("id") or item.get("restrictedAreaId")
        if not area_id:
            continue
        enabled = item.get("enabled")
        status = item.get("status")
        is_inactive = enabled is False or (
            isinstance(status, str) and bool(status.strip()) and status.strip().upper() != "ACTIVE"
        )
        if is_inactive:
            inactive_ids.add(str(area_id))
    return inactive_ids


def _filter_active_camera_roi_entries(raw: Any, inactive_area_ids: set[str]) -> Any:
    if not inactive_area_ids or not isinstance(raw, list):
        return raw
    filtered: list[Any] = []
    for item in raw:
        if isinstance(item, dict):
            area_id = item.get("restrictedAreaId") or item.get("id")
            if area_id is not None and str(area_id) in inactive_area_ids:
                continue
        filtered.append(item)
    return filtered


def _extract_roi_polygons_from_config(
    cfg: Optional[dict],
    extra_restricted_areas: Optional[List[Any]] = None,
    *,
    include_site_fallback: bool = False,
) -> Optional[List[Any]]:
    polygons: List[Any] = []
    seen_signatures: set[tuple[tuple[float, float], ...]] = set()
    inactive_area_ids = _extract_inactive_area_ids(extra_restricted_areas)

    def _append_unique(items: List[Any]) -> None:
        for poly in items:
            sig = _polygon_signature(poly)
            if sig and sig not in seen_signatures:
                seen_signatures.add(sig)
                polygons.append(poly)

    if isinstance(cfg, dict):
        # Ưu tiên roiPolygons riêng của camera (lọc bỏ vùng cấm đã INACTIVE ở Site);
        # chỉ fallback về roiPolygon cũ nếu roiPolygons chưa được khai báo.
        raw_roi_polygons = cfg.get("roiPolygons")
        has_explicit_multi = isinstance(raw_roi_polygons, list) and len(raw_roi_polygons) > 0
        if has_explicit_multi:
            filtered_multi = _filter_active_camera_roi_entries(raw_roi_polygons, inactive_area_ids)
            _append_unique(_normalize_polygon_list(filtered_multi))
        else:
            _append_unique(_normalize_polygon_list(cfg.get("roiPolygon")))

        local_areas = _filter_active_camera_roi_entries(cfg.get("restrictedAreas"), inactive_area_ids)
        _append_unique(_normalize_polygon_list(local_areas))

    # Không tự trộn vùng cấm từ camera khác trong Site trừ khi bật include_site_fallback=True
    if include_site_fallback and extra_restricted_areas:
        _append_unique(_normalize_polygon_list(extra_restricted_areas))

    if len(polygons) > MAX_ROI_POLYGONS:
        polygons = polygons[:MAX_ROI_POLYGONS]

    return polygons or None


def _resolve_safe_local_model_path(
    raw_model_path: Optional[str],
    models_dir: Path,
) -> Optional[str]:
    """Xác thực an toàn đường dẫn weights cục bộ trong models_dir (chặn traversal/URL bên ngoài)."""
    if not raw_model_path or not isinstance(raw_model_path, str):
        return None
    normalized = raw_model_path.strip().replace("\\", "/")
    if not normalized or ".." in normalized or "://" in normalized:
        return None
    if normalized.startswith("models/"):
        normalized = normalized[len("models/"):]
    if not normalized or normalized.startswith("/"):
        return None
    try:
        base_dir = models_dir.resolve()
        candidate = (base_dir / normalized).resolve()
    except OSError:
        return None
    if (
        not candidate.is_relative_to(base_dir)
        or candidate.suffix.lower() not in (".pt", ".onnx")
        or not candidate.is_file()
    ):
        return None
    return str(candidate)


class CameraSyncManager:
    """Quản lý vòng đời tự động bật/tắt/đồng bộ các camera công trường ONLINE 24/7 và đẩy telemetry AI."""

    def __init__(
        self,
        manager: LiveEngineManager = live_engine_manager,
        dispatch_enabled: bool = config.LIVE_DISPATCH_DEFAULT,
        sync_interval_s: float = config.AI_CAMERA_SYNC_INTERVAL_S,
        telemetry_enabled: bool = config.AI_TELEMETRY_ENABLED,
        telemetry_push_interval_s: float = config.AI_TELEMETRY_PUSH_INTERVAL_S,
        models_dir: Optional[Path] = None,
        enable_reporting_sync: Optional[bool] = None,
        model_poll_interval_s: float = config.AI_MODEL_POLL_INTERVAL_S,
        cluster_coordinator: Optional[WorkerClusterCoordinator] = None,
    ):
        self.manager = manager
        self.dispatch_enabled = bool(dispatch_enabled)
        self.sync_interval_s = max(5.0, float(sync_interval_s))
        self.telemetry_enabled = bool(telemetry_enabled)
        self.telemetry_push_interval_s = max(5.0, float(telemetry_push_interval_s))
        self.model_poll_interval_s = max(0.0, float(model_poll_interval_s))
        self.models_dir = (
            models_dir
            if models_dir is not None
            else (Path(__file__).resolve().parent.parent / "models")
        )
        self.enable_reporting_sync = (
            bool(enable_reporting_sync)
            if enable_reporting_sync is not None
            else (not bool(os.getenv("PYTEST_CURRENT_TEST")))
        )
        self._sync_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._telemetry_stop_event = threading.Event()
        self._telemetry_thread: Optional[threading.Thread] = None

        self.last_sync_at: Optional[str] = None
        self.last_sync_ok: Optional[bool] = None
        self.last_sync_error: Optional[str] = None
        self.last_synced_count: int = 0
        self.skipped_over_limit: List[str] = []
        self.dynamic_max_sessions: Optional[int] = None
        self._known_db_camera_codes: set[str] = set()

        self.active_model_version_id: Optional[str] = None
        self.active_model_version: Optional[str] = None
        self.active_model_path: Optional[str] = None
        self.active_model_expected_path: Optional[str] = None
        self.active_model_sync_status: str = "not_synced"
        self.active_model_sync_message: Optional[str] = None
        self.last_model_sync_at: Optional[str] = None
        self._loaded_model_version_id: Optional[str] = None
        self._last_model_poll_monotonic: float = 0.0
        self._deploy_generation: int = 0
        self.last_telemetry_push_at: Optional[str] = None
        self.last_telemetry_pushed_count: int = 0
        self.last_telemetry_failed_count: int = 0
        self._last_telemetry_monotonic: float = 0.0
        self._last_catalog_poll_monotonic: float = 0.0
        self.catalog_poll_interval_s: float = max(
            15.0, float(getattr(config, "AI_CATALOG_POLL_INTERVAL_S", 300.0))
        )
        self.last_catalog_sync_at: Optional[str] = None
        self.last_catalog_rule_count: int = len(rule_catalog_registry.get_all_rules())
        self._hot_reload_subscriber: Optional[HotReloadSubscriber] = None
        self.cluster_coordinator: WorkerClusterCoordinator = (
            cluster_coordinator if cluster_coordinator is not None else WorkerClusterCoordinator()
        )
        if hasattr(self.manager, "set_telemetry_flush_callback"):
            self.manager.set_telemetry_flush_callback(self.flush_session_telemetry)

    def flush_session_telemetry(self, sess: Any) -> bool:
        """Best-effort flush telemetry tích lũy trước khi dừng hoặc đổi model session."""
        if not self.telemetry_enabled or sess is None:
            return False
        drained = sess.drain_telemetry_batch(
            default_model_version_id=self.loaded_model_version_id,
        )
        if not drained:
            return False
        payload, rollback = drained
        if push_ai_performance_telemetry_sync(payload):
            return True
        sess.restore_telemetry_batch(rollback)
        return False

    @property
    def loaded_model_version_id(self) -> Optional[str]:
        """Version ID tương ứng với weights đã nạp cục bộ (không trỏ sang bản bị weights_missing)."""
        return self._loaded_model_version_id

    def get_status(self, max_sessions_override: Optional[int] = None) -> Dict[str, Any]:
        return {
            "last_sync_at": self.last_sync_at,
            "last_sync_ok": self.last_sync_ok,
            "last_sync_error": self.last_sync_error,
            "last_synced_count": self.last_synced_count,
            "skipped_over_limit": list(self.skipped_over_limit),
            "dynamic_max_sessions": self.dynamic_max_sessions,
            "max_sessions": (
                max_sessions_override
                if max_sessions_override is not None
                else self.manager.get_max_sessions()
            ),
            "dispatch_enabled": self.dispatch_enabled,
            "active_model_version_id": self.active_model_version_id,
            "active_model_version": self.active_model_version,
            "active_model_path": self.active_model_path,
            "active_model_expected_path": self.active_model_expected_path,
            "active_model_sync_status": self.active_model_sync_status,
            "active_model_sync_message": self.active_model_sync_message,
            "last_model_sync_at": self.last_model_sync_at,
            "telemetry_enabled": self.telemetry_enabled,
            "telemetry_push_interval_s": self.telemetry_push_interval_s,
            "last_telemetry_push_at": self.last_telemetry_push_at,
            "last_telemetry_pushed_count": self.last_telemetry_pushed_count,
            "last_telemetry_failed_count": self.last_telemetry_failed_count,
            "catalog_loaded_from_remote": rule_catalog_registry.loaded_from_remote,
            "catalog_rule_count": self.last_catalog_rule_count,
            "last_catalog_sync_at": self.last_catalog_sync_at,
            "sharding": self.cluster_coordinator.get_status(owned_cameras_count=self.last_synced_count),
            "hot_reload": (
                self._hot_reload_subscriber.get_status()
                if self._hot_reload_subscriber is not None
                else {
                    "redis_enabled": False,
                    "redis_connected": False,
                    "kafka_enabled": False,
                    "kafka_connected": False,
                    "kafka_group_id": getattr(config, "AI_HOT_RELOAD_KAFKA_GROUP_ID", "ppe-ai-hot-reload-group"),
                    "events_received": 0,
                    "last_event_at": None,
                    "last_channel": None,
                    "last_error": None,
                }
            ),
        }

    def sync_rule_catalog_once(self) -> int:
        """Nạp danh mục SafetyRuleCatalog từ Site Service và cập nhật dynamic label aliases."""
        self._last_catalog_poll_monotonic = time.monotonic()
        items = fetch_rule_catalog_sync(include_archived=False)
        if items:
            count = rule_catalog_registry.update_from_api_payload(items)
            self.last_catalog_rule_count = count
            self.last_catalog_sync_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            count = len(rule_catalog_registry.get_all_rules())
            self.last_catalog_rule_count = count
        # Luôn đồng bộ bảng alias từ registry (bao gồm cả builtin fallback)
        extra_classes: set[str] = set()
        for sess in self.manager.iter_sessions():
            caps = getattr(sess, "model_capabilities", None)
            if isinstance(caps, dict):
                for cls_name in caps.get("supportedClasses") or []:
                    if isinstance(cls_name, str) and cls_name.strip():
                        extra_classes.add(cls_name.strip().lower())
        set_dynamic_label_aliases(
            rule_catalog_registry.build_class_alias_map(extra_supported_classes=extra_classes or None)
        )
        return count

    def _resolve_session_model(
        self,
        rules: Optional[SafetyRulesConfig],
    ) -> tuple[Optional[str], Optional[str], bool]:
        """Tôn trọng modelVersionId/modelPath theo Site/Zone/Camera trước khi fallback global model."""
        if rules is not None:
            raw_path = getattr(rules, "model_path", None)
            raw_mv_id = getattr(rules, "model_version_id", None)
            resolved_override = _resolve_safe_local_model_path(raw_path, self.models_dir)
            if resolved_override is not None:
                is_distinct = (
                    (raw_mv_id and raw_mv_id != self.active_model_version_id)
                    or (
                        self.active_model_path is not None
                        and _normalize_model_path(resolved_override) != _normalize_model_path(self.active_model_path)
                    )
                )
                return resolved_override, raw_mv_id, bool(is_distinct)
        return self.active_model_path, self.loaded_model_version_id, False

    def reload_rules_targeted(
        self,
        *,
        site_id: Optional[str] = None,
        zone_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        reload_catalog: bool = False,
    ) -> Dict[str, Any]:
        """Hot-reload cấu hình quy tắc có đích theo cameraId / zoneId / siteId (không polling toàn hệ thống)."""
        if reload_catalog:
            self.sync_rule_catalog_once()

        reloaded_cameras: List[str] = []
        reset_rules_by_camera: Dict[str, List[str]] = {}
        model_restarted_cameras: List[str] = []

        with self._sync_lock:
            sessions = self.manager.iter_sessions()
            for sess in sessions:
                if sess.status in ("stopped", "error"):
                    continue
                if camera_id:
                    matches = (
                        sess.camera_uuid == camera_id
                        or sess.camera_id == camera_id
                        or getattr(sess, "_sync_camera_uuid", None) == camera_id
                    )
                    if not matches:
                        continue
                elif zone_id:
                    sess_zone = getattr(sess, "zone_id", None)
                    if site_id and sess.site_id != site_id:
                        continue
                    if sess_zone and sess_zone != zone_id:
                        continue
                elif site_id:
                    if sess.site_id != site_id:
                        continue
                elif not sess.managed:
                    continue

                lookup_cam_id = sess.camera_uuid or (sess.camera_id if UUID_RE.match(sess.camera_id) else None)
                rules = fetch_effective_rules_sync(
                    camera_id=lookup_cam_id,
                    site_id=sess.site_id,
                )
                if rules is None:
                    continue

                # Cập nhật bảng alias nếu model mới khai báo thêm supportedClasses
                caps = getattr(rules, "model_capabilities", None)
                if isinstance(caps, dict) and caps.get("supportedClasses"):
                    set_dynamic_label_aliases(
                        rule_catalog_registry.build_class_alias_map(
                            extra_supported_classes=caps.get("supportedClasses")
                        )
                    )

                eff_model_path, eff_mv_id, is_override = self._resolve_session_model(rules)
                model_changed = bool(
                    eff_model_path
                    and _normalize_model_path(eff_model_path) != _normalize_model_path(sess.model_path)
                )

                if model_changed:
                    try:
                        reload_source = sess.source
                        reload_trusted = bool(getattr(sess, "trusted_internal_media", False))
                        logical_src = getattr(sess, "logical_source", None)
                        media_file_id = parse_camera_media_file_id(logical_src or "")
                        if media_file_id:
                            resigned = resolve_media_video_presigned_url_sync(
                                media_file_id,
                                site_id=sess.site_id,
                            )
                            if resigned:
                                reload_source = resigned
                                reload_trusted = True
                        self.manager.start_session(
                            camera_id=sess.camera_id,
                            camera_uuid=sess.camera_uuid,
                            source=reload_source,
                            logical_source=logical_src,
                            trusted_internal_media=reload_trusted,
                            site_id=sess.site_id,
                            zone_id=rules.zone_id or getattr(sess, "zone_id", None),
                            owner_user_id=getattr(sess, "owner_user_id", None),
                            owner_site_id=getattr(sess, "owner_site_id", None),
                            model_path=eff_model_path,
                            model_version_id=eff_mv_id,
                            model_override=is_override,
                            model_capabilities=caps,
                            target_fps=sess.target_fps,
                            ai_fps=sess.ai_fps,
                            roi_polygons=sess.roi_polygons,
                            confirmation_duration_s=rules.helmet_confirmation_s,
                            confirmation_duration_vest_s=rules.vest_confirmation_s,
                            confirmation_duration_restricted_s=rules.restricted_area_confirmation_s,
                            cooldown_s=float(rules.cooldown_s),
                            confidence_threshold=rules.confidence,
                            enable_no_helmet=rules.enable_no_helmet,
                            enable_no_vest=rules.enable_no_vest,
                            enable_restricted_area=rules.enable_restricted_area,
                            rule_configs=rules.rule_configs,
                            config_version=rules.config_version,
                            enable_scene_cut=sess.enable_scene_cut,
                            dispatch_enabled=sess.dispatch_enabled,
                            auto_reconnect=sess.auto_reconnect,
                            loop_on_eof=sess.loop_on_eof,
                            managed=sess.managed,
                        )
                        model_restarted_cameras.append(sess.camera_id)
                        reloaded_cameras.append(sess.camera_id)
                    except Exception as exc:
                        logger.warning("[%s] Targeted model hot-reload failed: %s", sess.camera_id, exc)
                else:
                    changed_codes = sess.update_config(
                        enable_no_helmet=rules.enable_no_helmet,
                        enable_no_vest=rules.enable_no_vest,
                        enable_restricted_area=rules.enable_restricted_area,
                        confirmation_duration_s=rules.helmet_confirmation_s,
                        confirmation_duration_vest_s=rules.vest_confirmation_s,
                        confirmation_duration_restricted_s=rules.restricted_area_confirmation_s,
                        cooldown_s=float(rules.cooldown_s),
                        confidence_threshold=rules.confidence,
                        rule_configs=rules.rule_configs,
                        config_version=rules.config_version,
                        zone_id=rules.zone_id,
                        model_override=is_override,
                        model_capabilities=caps,
                    )
                    reloaded_cameras.append(sess.camera_id)
                    if changed_codes:
                        reset_rules_by_camera[sess.camera_id] = sorted(changed_codes)

        return {
            "reloaded_cameras": reloaded_cameras,
            "model_restarted_cameras": model_restarted_cameras,
            "selective_resets": reset_rules_by_camera,
            "catalog_reloaded": bool(reload_catalog),
        }

    def handle_catalog_updated(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Hot-reload event received: ppe.catalog.updated (%s)", payload.get("code") or payload.get("action") or "*")
        return self.reload_rules_targeted(reload_catalog=True)

    def handle_rules_updated(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        site_id = str(payload.get("siteId") or "").strip() or None
        zone_id = str(payload.get("zoneId") or "").strip() or None
        camera_id = str(payload.get("cameraId") or "").strip() or None
        logger.info(
            "Hot-reload event received: ppe.rules.updated (site=%s, zone=%s, camera=%s)",
            site_id, zone_id, camera_id,
        )
        return self.reload_rules_targeted(
            site_id=site_id,
            zone_id=zone_id,
            camera_id=camera_id,
            reload_catalog=False,
        )

    def handle_model_deployed(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        logger.info(
            "Hot-reload event received: ppe.ai_model.deployed (version=%s, path=%s)",
            payload.get("version"), payload.get("modelPath"),
        )
        return self.apply_deployed_model_sync(
            version_id=payload.get("versionId") or payload.get("id"),
            version=payload.get("version"),
            model_path=payload.get("modelPath"),
            trigger=EVENT_AI_MODEL_DEPLOYED,
            async_reload=True,
        )

    def start_hot_reload(self) -> None:
        if self._hot_reload_subscriber is None:
            self._hot_reload_subscriber = HotReloadSubscriber(
                on_catalog_updated=self.handle_catalog_updated,
                on_rules_updated=self.handle_rules_updated,
                on_model_deployed=self.handle_model_deployed,
                worker_id=self.cluster_coordinator.worker_id,
                sharding_active=self.cluster_coordinator.is_sharding_active,
            )
        self._hot_reload_subscriber.start()

    def stop_hot_reload(self) -> None:
        if self._hot_reload_subscriber is not None:
            self._hot_reload_subscriber.stop()

    def _perform_session_reloads(
        self,
        sessions_to_reload: List[Any],
        resolved_local_path: str,
        target_mv_id: Optional[str],
        expected_generation: Optional[int] = None,
    ) -> int:
        reloaded = 0
        failed = 0
        with self._sync_lock:
            for sess in sessions_to_reload:
                if expected_generation is not None and self._deploy_generation != expected_generation:
                    logger.info(
                        "Stopping stale model hot-reload (gen=%s != current=%s)",
                        expected_generation,
                        self._deploy_generation,
                    )
                    return reloaded
                try:
                    reload_source = sess.source
                    reload_trusted = bool(getattr(sess, "trusted_internal_media", False))
                    logical_src = getattr(sess, "logical_source", None)
                    media_file_id = parse_camera_media_file_id(logical_src or "")
                    if media_file_id:
                        resigned = resolve_media_video_presigned_url_sync(
                            media_file_id,
                            site_id=sess.site_id,
                        )
                        if resigned:
                            reload_source = resigned
                            reload_trusted = True
                    self.manager.start_session(
                        camera_id=sess.camera_id,
                        camera_uuid=sess.camera_uuid,
                        source=reload_source,
                        logical_source=logical_src,
                        trusted_internal_media=reload_trusted,
                        site_id=sess.site_id,
                        zone_id=getattr(sess, "zone_id", None),
                        owner_user_id=getattr(sess, "owner_user_id", None),
                        owner_site_id=getattr(sess, "owner_site_id", None),
                        model_path=resolved_local_path,
                        model_version_id=target_mv_id,
                        model_override=bool(getattr(sess, "model_override", False)),
                        model_capabilities=getattr(sess, "model_capabilities", None),
                        target_fps=sess.target_fps,
                        ai_fps=sess.ai_fps,
                        roi_polygons=sess.roi_polygons,
                        confirmation_duration_s=sess.confirmation_duration_s,
                        confirmation_duration_vest_s=sess.confirmation_duration_vest_s,
                        confirmation_duration_restricted_s=getattr(sess, "confirmation_duration_restricted_s", None),
                        cooldown_s=sess.cooldown_s,
                        confidence_threshold=sess.confidence_threshold,
                        enable_no_helmet=sess.enable_no_helmet,
                        enable_no_vest=sess.enable_no_vest,
                        enable_restricted_area=sess.enable_restricted_area,
                        rule_configs=getattr(sess, "rule_configs", None),
                        config_version=getattr(sess, "config_version", 1),
                        enable_scene_cut=sess.enable_scene_cut,
                        dispatch_enabled=sess.dispatch_enabled,
                        auto_reconnect=sess.auto_reconnect,
                        loop_on_eof=sess.loop_on_eof,
                        managed=sess.managed,
                    )
                    reloaded += 1
                except Exception as reload_err:
                    failed += 1
                    logger.warning(
                        "[%s] Failed hot-reloading deployed model '%s': %s",
                        sess.camera_id,
                        resolved_local_path,
                        reload_err,
                    )

            if expected_generation is None or self._deploy_generation == expected_generation:
                if failed > 0:
                    self.active_model_sync_status = "reload_error"
                    self.active_model_sync_message = (
                        f"Loaded {Path(resolved_local_path).name} but failed reloading {failed} camera session(s)"
                    )
                else:
                    self.active_model_sync_status = "synced"
                    self.active_model_sync_message = (
                        f"Loaded local weights {Path(resolved_local_path).name}"
                    )
        evict_unused_detectors(resolved_local_path)
        return reloaded

    def _reload_and_sync_background(
        self,
        sessions_to_reload: List[Any],
        resolved_local_path: str,
        target_mv_id: Optional[str],
        expected_generation: Optional[int] = None,
    ) -> None:
        self._perform_session_reloads(
            sessions_to_reload,
            resolved_local_path,
            target_mv_id,
            expected_generation=expected_generation,
        )
        if expected_generation is not None and self._deploy_generation != expected_generation:
            return
        try:
            self.sync_once()
        except Exception as exc:
            logger.debug("Background post-reload sync skipped: %s", exc)

    def apply_deployed_model_sync(
        self,
        *,
        version_id: Optional[str] = None,
        version: Optional[str] = None,
        model_path: Optional[str] = None,
        models_dir: Optional[Path] = None,
        trigger: Optional[str] = None,
        async_reload: bool = False,
    ) -> Dict[str, Any]:
        """Áp dụng thông tin phiên bản mô hình vừa deploy và hot-reload các phiên managed nếu weights thay đổi."""
        with self._sync_lock:
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            target_models_dir = models_dir if models_dir is not None else self.models_dir

            if version_id and UUID_RE.match(str(version_id)):
                self.active_model_version_id = str(version_id)
            if isinstance(version, str) and version.strip():
                self.active_model_version = version.strip()
            self.active_model_expected_path = (
                model_path.strip()
                if isinstance(model_path, str) and model_path.strip()
                else None
            )
            self.last_model_sync_at = now_iso

            self._deploy_generation += 1
            generation = self._deploy_generation

            resolved_local_path = _resolve_safe_local_model_path(model_path, target_models_dir)
            reloaded_sessions = 0

            if resolved_local_path is not None:
                self.active_model_path = resolved_local_path
                self._loaded_model_version_id = self.active_model_version_id
                self.active_model_sync_status = "synced"
                self.active_model_sync_message = (
                    f"Loaded local weights {Path(resolved_local_path).name}"
                )

                target_norm = _normalize_model_path(resolved_local_path)
                to_reload = []
                for sess in self.manager.iter_sessions():
                    if not sess.managed:
                        continue
                    # Tôn trọng override model riêng của Site/Zone/Camera (không ghi đè khi deploy global)
                    if getattr(sess, "model_override", False):
                        continue
                    if _normalize_model_path(sess.model_path) == target_norm:
                        if self.active_model_version_id:
                            sess.model_version_id = self.active_model_version_id
                    elif sess.status in ("initializing", "running", "reconnecting"):
                        to_reload.append(sess)

                if not to_reload and not os.getenv("PYTEST_CURRENT_TEST"):
                    threading.Thread(
                        target=preload_detector,
                        args=(resolved_local_path,),
                        daemon=True,
                        name="model-deploy-prewarm",
                    ).start()

                if to_reload:
                    if async_reload:
                        reloaded_sessions = len(to_reload)
                        self.active_model_sync_status = "reloading"
                        self.active_model_sync_message = (
                            f"Scheduled hot-reload for {reloaded_sessions} camera session(s) using {Path(resolved_local_path).name}"
                        )
                        threading.Thread(
                            target=self._reload_and_sync_background,
                            args=(to_reload, resolved_local_path, self.active_model_version_id, generation),
                            daemon=True,
                            name="model-hot-reload",
                        ).start()
                    else:
                        reloaded_sessions = self._perform_session_reloads(
                            to_reload,
                            resolved_local_path,
                            self.active_model_version_id,
                            expected_generation=generation,
                        )

                logger.info(
                    "Applied deployed AI model sync (%s v%s, path=%s, reloaded=%d, status=%s)",
                    self.active_model_version_id or "unknown",
                    self.active_model_version or "unknown",
                    Path(resolved_local_path).name,
                    reloaded_sessions,
                    self.active_model_sync_status,
                )
                return {
                    "applied": True,
                    "status": self.active_model_sync_status,
                    "trigger": trigger or EVENT_AI_MODEL_DEPLOYED,
                    "version_id": self.active_model_version_id,
                    "version": self.active_model_version,
                    "model_path": resolved_local_path,
                    "expected_model_path": self.active_model_expected_path,
                    "reloaded_sessions": reloaded_sessions,
                    "reason": "model_reloading_async" if (to_reload and async_reload) else "model_reloaded",
                    "message": self.active_model_sync_message,
                }

            # Weights mới không khả dụng cục bộ -> giữ nguyên sess.model_version_id của weights đang chạy
            if self.active_model_expected_path:
                self.active_model_sync_status = "weights_missing"
                self.active_model_sync_message = (
                    f"Deployed version {self.active_model_version or self.active_model_version_id or 'unknown'} "
                    f"references '{self.active_model_expected_path}', which is not available locally in {target_models_dir}"
                )
                logger.warning(
                    "AI model deploy sync warning: %s",
                    self.active_model_sync_message,
                )
            elif self.active_model_version_id:
                self._loaded_model_version_id = self.active_model_version_id
                self.active_model_sync_status = "synced"
                self.active_model_sync_message = (
                    f"Tracked active version {self.active_model_version or self.active_model_version_id} without local weight override"
                )
            else:
                self.active_model_sync_status = "not_synced"
                self.active_model_sync_message = "No active model version metadata provided"

            return {
                "applied": bool(self.active_model_version_id),
                "status": self.active_model_sync_status,
                "trigger": trigger or EVENT_AI_MODEL_DEPLOYED,
                "version_id": self.active_model_version_id,
                "version": self.active_model_version,
                "model_path": self.active_model_path,
                "expected_model_path": self.active_model_expected_path,
                "reloaded_sessions": 0,
                "reason": "version_tracked_local_weights_unavailable",
                "message": self.active_model_sync_message,
            }

    def sync_active_model_once(self) -> Optional[Dict[str, Any]]:
        """Truy vấn active model version từ Reporting Service và đồng bộ nội bộ nếu có thay đổi."""
        with self._sync_lock:
            self._last_model_poll_monotonic = time.monotonic()
            active = fetch_internal_active_model_version_sync()
            if not active:
                return None

            raw_vid = active.get("id")
            next_vid = str(raw_vid) if raw_vid and UUID_RE.match(str(raw_vid)) else None
            raw_expected = active.get("modelPath")
            next_expected = (
                raw_expected.strip()
                if isinstance(raw_expected, str) and raw_expected.strip()
                else None
            )
            resolved_next = _resolve_safe_local_model_path(next_expected, self.models_dir)
            same_resolved_state = (
                resolved_next is None
                if (self.active_model_sync_status == "weights_missing" or next_expected is None)
                else resolved_next == self.active_model_path
            )

            if (
                self.active_model_sync_status not in ("not_synced", "reload_error")
                and next_vid == self.active_model_version_id
                and next_expected == self.active_model_expected_path
                and same_resolved_state
            ):
                self.last_model_sync_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                return {
                    "applied": False,
                    "status": self.active_model_sync_status,
                    "trigger": "reporting_poll",
                    "version_id": self.active_model_version_id,
                    "version": self.active_model_version,
                    "model_path": self.active_model_path,
                    "expected_model_path": self.active_model_expected_path,
                    "reloaded_sessions": 0,
                    "reason": "unchanged",
                    "message": self.active_model_sync_message,
                }

            return self.apply_deployed_model_sync(
                version_id=next_vid,
                version=active.get("version"),
                model_path=next_expected,
                trigger="reporting_poll",
            )

    def flush_telemetry_once(self, force: bool = False) -> Dict[str, Any]:
        """Thu thập telemetry thực tế theo từng camera và đẩy về Reporting Service định kỳ."""
        if not self.telemetry_enabled:
            return {"skipped": True, "reason": "telemetry_disabled", "pushed": 0, "failed": 0}

        now_mono = time.monotonic()
        if (
            not force
            and self._last_telemetry_monotonic > 0
            and (now_mono - self._last_telemetry_monotonic) < self.telemetry_push_interval_s
        ):
            return {"skipped": True, "reason": "interval_not_elapsed", "pushed": 0, "failed": 0}

        pushed = 0
        failed = 0
        for sess in self.manager.iter_sessions():
            drained = sess.drain_telemetry_batch(
                default_model_version_id=self.loaded_model_version_id,
            )
            if not drained:
                continue
            payload, rollback = drained
            if push_ai_performance_telemetry_sync(payload):
                pushed += 1
            else:
                sess.restore_telemetry_batch(rollback)
                failed += 1

        self._last_telemetry_monotonic = time.monotonic()
        self.last_telemetry_push_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.last_telemetry_pushed_count = pushed
        self.last_telemetry_failed_count = failed
        return {"skipped": False, "pushed": pushed, "failed": failed}

    def sync_once(self) -> Dict[str, Any]:
        """Thực hiện 1 lượt đồng bộ cấu hình động + danh sách camera ONLINE 24/7."""
        with self._sync_lock:
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            # 1. Cập nhật giới hạn phiên động từ Identity SystemConfig nếu khả dụng
            dyn_limit = fetch_dynamic_live_max_sessions_sync()
            if dyn_limit is not None:
                self.dynamic_max_sessions = dyn_limit
                if self.manager.get_max_sessions() != dyn_limit:
                    self.manager.set_max_sessions(dyn_limit)
                    logger.info(
                        "Dynamic ai.live_max_sessions updated -> %d",
                        dyn_limit,
                    )

            # 1.5. Đồng bộ định kỳ active model version & danh mục quy tắc (phòng khi push event trượt)
            if self.enable_reporting_sync:
                now_mono = time.monotonic()
                poll_due = (
                    self.active_model_version_id is None
                    or self._last_model_poll_monotonic <= 0.0
                    or (now_mono - self._last_model_poll_monotonic) >= self.model_poll_interval_s
                )
                if poll_due:
                    self.sync_active_model_once()

                catalog_due = (
                    self._last_catalog_poll_monotonic <= 0.0
                    or (now_mono - self._last_catalog_poll_monotonic) >= self.catalog_poll_interval_s
                )
                if catalog_due:
                    self.sync_rule_catalog_once()

            # 2. Nếu có sự kiện tồn đọng ở offline SQLite buffer, thử flush lại
            try:
                if pending_count() > 0:
                    flushed = flush_offline_buffer(sync=True)
                    if flushed > 0:
                        logger.info("Flushed %d buffered violation events to Backend", flushed)
            except Exception as flush_err:
                logger.debug("Offline buffer flush skipped: %s", flush_err)

            # 2.5. Cập nhật trạng thái thành viên cụm worker (sharding) và kiểm tra fail-closed
            if not self.cluster_coordinator.refresh_membership():
                for sess in self.manager.list_sessions():
                    if sess.get("managed"):
                        cid = sess["camera_id"]
                        logger.warning("[%s] Stopping managed session (cluster coordinator fail-closed)", cid)
                        self.manager.stop_session(cid)
                self.last_sync_at = now_iso
                self.last_sync_ok = False
                self.last_sync_error = "Cluster coordinator fail-closed (Redis unreachable or lease expired)"
                self.last_synced_count = 0
                self.skipped_over_limit = []
                return self.get_status()

            # 3. Lấy danh sách camera ONLINE từ Camera Service (giữ nguyên URL gốc qua M2M)
            active_cams = fetch_internal_active_streams_sync(status="ONLINE")
            if active_cams is None:
                self.last_sync_at = now_iso
                self.last_sync_ok = False
                self.last_sync_error = "Camera Service chưa sẵn sàng hoặc từ chối xác thực nội bộ"
                return self.get_status()

            desired_map: Dict[str, dict] = {}
            for cam in active_cams:
                if not isinstance(cam, dict):
                    continue
                code = str(cam.get("code") or cam.get("id") or "").strip()
                stream_url = str(cam.get("streamUrl") or "").strip()
                if not code or not stream_url:
                    continue
                desired_map[code] = cam
            self._known_db_camera_codes.update(desired_map.keys())

            owned_desired_map: Dict[str, dict] = {}
            owned_shard_keys: set[str] = set()
            for code, cam in desired_map.items():
                shard_key = str(cam.get("id") or code)
                if self.cluster_coordinator.owns_camera(shard_key, acquire_lease=True):
                    owned_desired_map[code] = cam
                    owned_shard_keys.add(shard_key)

            # 4. Dừng phiên được quản lý (managed=True) khi không còn ONLINE hoặc không thuộc shard này
            #    TRƯỚC KHI nhả lease Redis để tránh worker khác chiếm lease trước khi phiên cũ dừng hẳn.
            current_sessions = self.manager.list_sessions()
            for sess in current_sessions:
                cid = sess["camera_id"]
                if sess.get("managed") and cid not in owned_desired_map:
                    logger.info("[%s] Stopping managed session (camera offline or unassigned from worker shard)", cid)
                    self.manager.stop_session(cid)
                    self.cluster_coordinator.release_camera_lease(str(sess.get("camera_uuid") or cid))
                    continue

                if (
                    not sess.get("managed")
                    and sess.get("status") not in ("stopped", "error")
                    and cid not in desired_map
                ):
                    sess_obj = self.manager.get_session(cid)
                    linked_uuid = (
                        sess.get("camera_uuid")
                        or (getattr(sess_obj, "_sync_camera_uuid", None) if sess_obj else None)
                        or (cid if UUID_RE.match(cid) else None)
                    )
                    linked_code = (
                        None
                        if linked_uuid
                        else (cid if cid in self._known_db_camera_codes else None)
                    )
                    if linked_uuid or linked_code:
                        exists = check_internal_camera_exists_sync(
                            camera_id=linked_uuid,
                            code=linked_code,
                        )
                        if exists is False:
                            logger.info(
                                "[%s] Stopping orphaned unmanaged session (camera deleted from DB)",
                                cid,
                            )
                            self.manager.stop_session(cid)
                            self._known_db_camera_codes.discard(cid)

            self.cluster_coordinator.release_unowned_leases(owned_shard_keys)

            # 4b. Nếu max_sessions động vừa bị giảm thấp hơn số phiên đang chạy, cắt bớt phiên managed vượt ngưỡng
            after_cleanup = [
                s for s in self.manager.list_sessions() if s.get("status") not in ("stopped", "error")
            ]
            current_limit = self.manager.get_max_sessions()
            if len(after_cleanup) > current_limit:
                unmanaged_active = sum(1 for s in after_cleanup if not s.get("managed"))
                allowed_managed = max(0, current_limit - unmanaged_active)
                active_managed = [s for s in after_cleanup if s.get("managed")]
                if len(active_managed) > allowed_managed:
                    desired_order = list(owned_desired_map.keys())
                    rank_map = {code: idx for idx, code in enumerate(desired_order)}
                    # Giữ ưu tiên theo thứ tự owned_desired_map, dừng các phiên ở cuối
                    active_managed.sort(key=lambda s: rank_map.get(s["camera_id"], 10**6), reverse=True)
                    excess_count = len(active_managed) - allowed_managed
                    for excess_sess in active_managed[:excess_count]:
                        ecid = excess_sess["camera_id"]
                        logger.info(
                            "[%s] Stopping managed session due to reduced max_sessions=%d",
                            ecid,
                            current_limit,
                        )
                        self.manager.stop_session(ecid)

            # 5. Bật hoặc cập nhật cấu hình các camera ONLINE thuộc shard của worker này
            started_or_kept = 0
            skipped: List[str] = []
            for code, cam in owned_desired_map.items():
                cfg = cam.get("config") or {}
                if cfg.get("enabled") is False or cfg.get("processingEnabled") is False:
                    existing = self.manager.get_session(code)
                    if existing and existing.managed:
                        self.manager.stop_session(code)
                    continue

                capture_fps = float(cfg.get("captureFps") or 10.0)
                ai_fps = max(1.0, min(25.0, capture_fps))
                target_fps = max(25.0, ai_fps)

                existing_session = self.manager.get_session(code)
                rules = fetch_effective_rules_sync(
                    camera_id=cam.get("id"),
                    site_id=cam.get("siteId"),
                )
                roi_polygons = _extract_roi_polygons_from_config(
                    cfg,
                    extra_restricted_areas=(
                        getattr(rules, "restricted_areas", None)
                        if rules is not None
                        else None
                    ),
                )
                if rules is not None:
                    eff_no_helmet = bool(rules.enable_no_helmet)
                    eff_no_vest = bool(rules.enable_no_vest)
                    eff_restricted = bool(rules.enable_restricted_area)
                    eff_confidence = float(rules.confidence)
                    eff_confirm_helmet = float(rules.helmet_confirmation_s)
                    eff_confirm_vest = float(rules.vest_confirmation_s)
                    raw_restricted_confirm = getattr(rules, "restricted_area_confirmation_s", None)
                    eff_confirm_restricted = float(
                        raw_restricted_confirm if raw_restricted_confirm is not None else eff_confirm_helmet
                    )
                    eff_cooldown = float(rules.cooldown_s)
                elif existing_session is not None:
                    # Site Service tạm gián đoạn -> giữ nguyên cấu hình đang chạy, tuyệt đối không reset về mặc định
                    eff_no_helmet = existing_session.enable_no_helmet
                    eff_no_vest = existing_session.enable_no_vest
                    eff_restricted = existing_session.enable_restricted_area
                    eff_confidence = existing_session.confidence_threshold
                    eff_confirm_helmet = existing_session.confirmation_duration_s
                    eff_confirm_vest = existing_session.confirmation_duration_vest_s
                    existing_restricted = getattr(
                        existing_session, "confirmation_duration_restricted_s", None
                    )
                    eff_confirm_restricted = float(
                        existing_restricted if existing_restricted is not None else eff_confirm_helmet
                    )
                    eff_cooldown = existing_session.cooldown_s
                else:
                    eff_no_helmet = True
                    eff_no_vest = True
                    eff_restricted = True
                    eff_confidence = config.CONFIDENCE_THRESHOLD
                    eff_confirm_helmet = float(config.CONFIRMATION_DURATION_HELMET_S)
                    eff_confirm_vest = float(config.CONFIRMATION_DURATION_VEST_S)
                    eff_confirm_restricted = eff_confirm_helmet
                    eff_cooldown = float(config.COOLDOWN_DURATION_S)

                try:
                    raw_stream_url = str(cam["streamUrl"]).strip()
                    media_file_id = parse_camera_media_file_id(raw_stream_url)
                    trusted_media = False
                    logical_source = raw_stream_url
                    resolved_stream_url = raw_stream_url
                    existing_logical = getattr(existing_session, "logical_source", None) if existing_session else None
                    if media_file_id:
                        if (
                            existing_session is not None
                            and existing_logical == raw_stream_url
                            and existing_session.status in ("running", "initializing")
                        ):
                            resolved_stream_url = existing_session.source
                            trusted_media = bool(getattr(existing_session, "trusted_internal_media", True))
                        else:
                            presigned = resolve_media_video_presigned_url_sync(
                                media_file_id,
                                site_id=cam.get("siteId"),
                            )
                            if not presigned:
                                raise ValueError(f"Không thể lấy presigned URL cho media://{media_file_id}")
                            resolved_stream_url = presigned
                            trusted_media = True
                    else:
                        if str(raw_stream_url).lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
                            validate_stream_url_safety(
                                raw_stream_url,
                                allowed_rtsp_hosts=set(getattr(config, "LIVE_ALLOWED_RTSP_HOSTS", set()) or set()),
                                allowed_rtsp_cidrs=list(getattr(config, "LIVE_ALLOWED_RTSP_CIDRS", []) or []),
                            )

                    eff_model_path, eff_mv_id, eff_model_override = self._resolve_session_model(rules)
                    eff_rule_configs = (
                        getattr(rules, "rule_configs", None)
                        if rules is not None
                        else (getattr(existing_session, "rule_configs", None) if existing_session is not None else None)
                    )
                    eff_config_version = (
                        getattr(rules, "config_version", 1)
                        if rules is not None
                        else (getattr(existing_session, "config_version", 1) if existing_session is not None else 1)
                    )
                    eff_zone_id = (
                        (getattr(rules, "zone_id", None) if rules is not None else None)
                        or cam.get("zoneId")
                        or (getattr(existing_session, "zone_id", None) if existing_session is not None else None)
                    )
                    eff_model_caps = (
                        getattr(rules, "model_capabilities", None)
                        if rules is not None
                        else (getattr(existing_session, "model_capabilities", None) if existing_session is not None else None)
                    )
                    if isinstance(eff_model_caps, dict) and eff_model_caps.get("supportedClasses"):
                        set_dynamic_label_aliases(
                            rule_catalog_registry.build_class_alias_map(
                                extra_supported_classes=eff_model_caps.get("supportedClasses")
                            )
                        )

                    self.manager.start_session(
                        camera_id=code,
                        camera_uuid=cam.get("id"),
                        source=resolved_stream_url,
                        logical_source=logical_source,
                        trusted_internal_media=trusted_media,
                        site_id=cam.get("siteId"),
                        zone_id=eff_zone_id,
                        model_path=eff_model_path,
                        model_version_id=eff_mv_id,
                        model_override=eff_model_override,
                        model_capabilities=eff_model_caps,
                        target_fps=target_fps,
                        ai_fps=ai_fps,
                        roi_polygons=roi_polygons or [],
                        confirmation_duration_s=eff_confirm_helmet,
                        confirmation_duration_vest_s=eff_confirm_vest,
                        confirmation_duration_restricted_s=eff_confirm_restricted,
                        cooldown_s=eff_cooldown,
                        confidence_threshold=eff_confidence,
                        enable_no_helmet=eff_no_helmet,
                        enable_no_vest=eff_no_vest,
                        enable_restricted_area=eff_restricted,
                        rule_configs=eff_rule_configs,
                        config_version=eff_config_version,
                        enable_scene_cut=False,
                        dispatch_enabled=self.dispatch_enabled,
                        auto_reconnect=True,
                        loop_on_eof=True,
                        managed=True,
                    )
                    started_or_kept += 1
                except LiveSessionLimitError:
                    skipped.append(code)
                    logger.warning(
                        "[%s] Skipped camera sync (%s): reached max concurrent sessions (%d)",
                        code,
                        mask_source(cam.get("streamUrl")),
                        self.manager.get_max_sessions(),
                    )
                except Exception as exc:
                    logger.error("[%s] Failed starting synced camera: %s", code, mask_source(str(exc)))

            self.last_sync_at = now_iso
            self.last_sync_ok = True
            self.last_sync_error = None
            self.last_synced_count = started_or_kept
            self.skipped_over_limit = skipped
            return self.get_status()

    def _run_worker(self) -> None:
        logger.info(
            "24/7 Camera auto-sync started (interval=%.1fs, dispatch=%s)",
            self.sync_interval_s,
            self.dispatch_enabled,
        )
        while not self._stop_event.is_set():
            try:
                self.sync_once()
            except Exception as exc:
                logger.error("Unexpected error in CameraSyncManager loop: %s", mask_source(str(exc)))
            if (
                self.enable_reporting_sync
                and self.telemetry_enabled
                and not (self._telemetry_thread and self._telemetry_thread.is_alive())
            ):
                try:
                    self.flush_telemetry_once(force=False)
                except Exception as telem_exc:
                    logger.debug("Telemetry flush loop error: %s", telem_exc)
            if self._stop_event.wait(self.sync_interval_s):
                break
        logger.info("24/7 Camera auto-sync worker stopped")

    def _run_telemetry_worker(self) -> None:
        logger.info(
            "AI telemetry reporter started (interval=%.1fs)",
            self.telemetry_push_interval_s,
        )
        while not self._telemetry_stop_event.wait(self.telemetry_push_interval_s):
            if not self.enable_reporting_sync or not self.telemetry_enabled:
                continue
            try:
                self.flush_telemetry_once(force=True)
            except Exception as exc:
                logger.debug("Background telemetry reporter tick failed: %s", exc)
        logger.info("AI telemetry reporter stopped")

    def start_telemetry_background(self) -> None:
        if not self.telemetry_enabled:
            return
        if self._telemetry_thread and self._telemetry_thread.is_alive():
            return
        self._telemetry_stop_event.clear()
        self._telemetry_thread = threading.Thread(
            target=self._run_telemetry_worker,
            name="ai-telemetry-reporter",
            daemon=True,
        )
        self._telemetry_thread.start()

    def stop_telemetry_background(self) -> None:
        self._telemetry_stop_event.set()
        if self._telemetry_thread and self._telemetry_thread.is_alive():
            self._telemetry_thread.join(timeout=2.0)
        self._telemetry_thread = None

    def start_background(self) -> None:
        self.cluster_coordinator.start_heartbeat()
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_worker,
            name="camera-auto-sync",
            daemon=True,
        )
        self._thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self.stop_telemetry_background()
        self.stop_hot_reload()
        self.cluster_coordinator.stop_heartbeat()
        self.cluster_coordinator.deregister()
