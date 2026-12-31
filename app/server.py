"""
Production Live AI Server (:8000) — smart-ppe-ai-service.

Khởi chạy độc lập chế độ giám sát 24/7:
- Tự động đồng bộ camera ONLINE từ Camera Service (qua M2M token, không lộ RTSP password).
- Đọc cấu hình `ai.live_max_sessions` động từ Identity Service (hoặc PATCH /api/live/config).
- Bật sẵn dispatch sự kiện vi phạm thật tới MinIO + Incident Service.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import threading
from typing import Annotated, Optional
import uuid

from fastapi import Body, Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app import config
from app.constants import EVENT_AI_MODEL_DEPLOYED
from app.auth import (
    AuthContext,
    PERM_PPE_CAMERA_MANAGE,
    PERM_PPE_CAMERA_READ,
    PERM_PPE_MODEL_MANAGE,
    PERM_SYSTEM_CONFIG_MANAGE,
    PERM_SYSTEM_CONFIG_READ,
    _constant_time_token_equal,
    _extract_internal_token,
    require_admin_or_permission,
    require_any_permission,
)
from app.clients.backend_client import (
    close_shared_sync_client,
    fetch_effective_rules_sync,
    lookup_internal_camera_sync,
    parse_camera_media_file_id,
    resolve_media_video_presign_info_sync,
    resolve_media_video_presigned_url_sync,
    pick_media_video_stream_url,
)
from app.detection.multi_model import parse_auxiliary_models_spec
from app.events import flush_producer
from app.events.http_publisher import close_http_clients
from app.live_api import (
    ConfirmSeconds,
    Fps,
    LIVE_SOURCE_MAX_LEN,
    LiveRuleConfigInput,
    RoiPolygons,
    SafeId,
    UPLOAD_CHUNK_SIZE_BYTES,
    VIDEO_EXT,
    can_access_live_session,
    can_access_uploaded_file,
    create_common_live_router,
    is_valid_video_magic,
    parse_live_rule_configs_input,
    prune_old_uploads,
    record_upload_metadata,
    resolve_live_source,
    resolve_model_path,
)
from app.video.stream_security import validate_stream_url_safety
from app.video.video_reader import VideoReader, VideoSourceError, mask_source
from app.live_engine import (
    LiveSessionLimitError,
    live_engine_manager,
    preload_detector,
)
from app.observability import (
    ai_active_camera_sessions,
    ai_http_request_duration_seconds,
    ai_http_requests_total,
    configure_structured_logging,
    generate_trace_id,
    is_valid_trace_id,
    render_metrics,
    reset_trace_id,
    set_trace_id,
    verify_metrics_token,
)
import time
from app.live_sync import CameraSyncManager, _extract_roi_polygons_from_config, _resolve_safe_local_model_path

logger = logging.getLogger("ai_server")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = (ROOT_DIR / "models").resolve()
UPLOAD_DIR = (ROOT_DIR / "test-ui" / "uploads").resolve()

LIVE_DISPATCH_ENABLED = config.LIVE_DISPATCH_DEFAULT
LIVE_ALLOWED_RTSP_HOSTS = set(config.LIVE_ALLOWED_RTSP_HOSTS)

camera_sync_manager = CameraSyncManager(
    manager=live_engine_manager,
    dispatch_enabled=LIVE_DISPATCH_ENABLED,
    sync_interval_s=config.AI_CAMERA_SYNC_INTERVAL_S,
    models_dir=MODELS_DIR,
)


class ProductionLiveStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_id: SafeId = "CAM-01"
    camera_uuid: Optional[SafeId] = None
    source: Optional[Annotated[str, StringConstraints(min_length=1, max_length=LIVE_SOURCE_MAX_LEN)]] = None
    model: Optional[Annotated[str, StringConstraints(max_length=255)]] = None
    target_fps: Fps = 25.0
    ai_fps: Fps = 15.0
    roi_polygons: Optional[RoiPolygons] = None
    confirmation_duration_s: ConfirmSeconds = 2.0
    confirmation_duration_vest_s: Optional[ConfirmSeconds] = None
    confirmation_duration_restricted_s: Optional[ConfirmSeconds] = None
    cooldown_s: Optional[Annotated[float, Field(ge=1.0, le=3600.0, allow_inf_nan=False)]] = None
    confidence_threshold: Optional[Annotated[float, Field(ge=0.05, le=1.0, allow_inf_nan=False)]] = None
    enable_no_helmet: bool = True
    enable_no_vest: bool = True
    enable_restricted_area: bool = True
    enable_scene_cut: bool = False
    auto_reconnect: bool = True
    loop_on_eof: bool = True
    rule_configs: Optional[list[LiveRuleConfigInput]] = None
    auxiliary_models: Optional[list[dict]] = None


class RulesReloadRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    siteId: Optional[str] = None
    zoneId: Optional[str] = None
    cameraId: Optional[str] = None
    reloadCatalog: bool = False


class LiveRuntimeConfigPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_sessions: Optional[Annotated[int, Field(ge=1, le=256)]] = None
    trigger_sync: bool = False


class LiveSyncRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trigger: Optional[str] = None
    modelId: Optional[str] = None
    modelCode: Optional[str] = None
    modelName: Optional[str] = None
    modelType: Optional[str] = None
    versionId: Optional[str] = None
    version: Optional[str] = None
    modelPath: Optional[str] = None
    framework: Optional[str] = None
    inputSize: Optional[str] = None
    deployedAt: Optional[str] = None
    actorId: Optional[str] = None


def _startup_sync_and_prewarm() -> None:
    try:
        camera_sync_manager.sync_rule_catalog_once()
    except Exception as exc:
        logger.debug("Startup rule catalog sync skipped: %s", exc)
    try:
        camera_sync_manager.sync_active_model_once()
    except Exception as exc:
        logger.debug("Startup active model sync skipped: %s", exc)
    rec_model = MODELS_DIR / "yolo11s_joint_phase3.pt"
    target = (
        camera_sync_manager.active_model_path
        or (str(rec_model) if rec_model.exists() else config.YOLO_MODEL_PATH)
    )
    preload_detector(target)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_structured_logging("ai-service")
    if not os.getenv("PYTEST_CURRENT_TEST"):
        threading.Thread(
            target=_startup_sync_and_prewarm,
            daemon=True,
            name="model-prewarm",
        ).start()
        if config.AI_AUTO_SYNC_ENABLED:
            camera_sync_manager.start_background()
        camera_sync_manager.start_hot_reload()
        if config.AI_TELEMETRY_ENABLED:
            camera_sync_manager.start_telemetry_background()
    yield
    camera_sync_manager.stop_hot_reload()
    camera_sync_manager.stop_telemetry_background()
    camera_sync_manager.stop_background()
    try:
        await asyncio.to_thread(camera_sync_manager.flush_telemetry_once, True)
    except Exception:
        pass
    await asyncio.to_thread(live_engine_manager.stop_all)
    try:
        flush_producer(timeout=2.0, stop_poll_thread=True)
    except Exception:
        pass
    close_shared_sync_client()
    close_http_clients()


app = FastAPI(
    title="Smart PPE Monitoring — Production AI Live Server",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=config.AI_ALLOWED_HOSTS or ["127.0.0.1", "localhost"],
)


@app.middleware("http")
async def trace_and_metrics_middleware(request: Request, call_next):
    incoming = (
        request.headers.get("x-trace-id")
        or request.headers.get("x-request-id")
        or ""
    ).strip()
    trace_id = incoming if is_valid_trace_id(incoming) else generate_trace_id()
    token = set_trace_id(trace_id)
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Trace-Id"] = trace_id
        response.headers["X-Request-Id"] = trace_id
        return response
    finally:
        if request.url.path != "/metrics":
            route_obj = request.scope.get("route")
            route_label = getattr(route_obj, "path", None) or request.url.path
            elapsed = time.perf_counter() - start
            ai_http_requests_total.labels(
                method=request.method.upper(),
                route=route_label,
                status_code=str(status_code),
            ).inc()
            ai_http_request_duration_seconds.labels(
                method=request.method.upper(),
                route=route_label,
                status_code=str(status_code),
            ).observe(elapsed)
        reset_trace_id(token)


@app.middleware("http")
async def verify_gateway_secret_middleware(request: Request, call_next):
    if request.url.path in ("/health", "/metrics") or _extract_internal_token(request) is not None:
        return await call_next(request)

    expected_secret = (getattr(config, "GATEWAY_INTERNAL_SECRET", "") or "").strip()
    if expected_secret:
        provided = (request.headers.get("x-gateway-secret") or "").strip()
        if not provided or not _constant_time_token_equal(provided, expected_secret):
            return JSONResponse(
                status_code=403,
                content={"detail": "Truy cập trực tiếp không qua API Gateway bị từ chối"},
            )
    else:
        env_name = os.getenv("NODE_ENV", os.getenv("APP_ENV", "")).strip().lower()
        if env_name == "production" and not os.getenv("PYTEST_CURRENT_TEST"):
            return JSONResponse(
                status_code=503,
                content={"detail": "Cấu hình bảo mật API Gateway chưa sẵn sàng"},
            )
    return await call_next(request)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request):
    if not verify_metrics_token(
        request.headers.get("authorization"),
        request.headers.get("x-metrics-token"),
    ):
        return JSONResponse(status_code=403, content={"detail": "Forbidden"})
    try:
        sessions = live_engine_manager.list_sessions()
        active = sum(1 for s in sessions if s.get("status") not in ("stopped", "error"))
        ai_active_camera_sessions.set(active)
    except Exception:
        pass
    data, content_type = render_metrics()
    return Response(content=data, media_type=content_type, headers={"Cache-Control": "no-store"})


@app.get("/health", tags=["Health"], summary="Healthcheck của AI Production Server")
def health_check():
    sessions = live_engine_manager.list_sessions()
    active = sum(1 for s in sessions if s.get("status") not in ("stopped", "error"))
    sync_status = camera_sync_manager.get_status()
    return {
        "status": "ok",
        "service": "smart-ppe-ai-service",
        "mode": "production",
        "dispatch_enabled": LIVE_DISPATCH_ENABLED,
        "auto_sync_enabled": config.AI_AUTO_SYNC_ENABLED,
        "telemetry_enabled": config.AI_TELEMETRY_ENABLED,
        "active_sessions": active,
        "max_sessions": live_engine_manager.get_max_sessions(),
        "sync_ok": sync_status.get("last_sync_ok"),
        "active_model_version_id": sync_status.get("active_model_version_id"),
        "active_model_version": sync_status.get("active_model_version"),
        "active_model_sync_status": sync_status.get("active_model_sync_status"),
        "sharding": sync_status.get("sharding"),
        "hot_reload": sync_status.get("hot_reload"),
    }


def _sanitize_sync_status_for_auth(status: dict, auth: AuthContext) -> dict:
    if auth.is_internal or auth.is_admin:
        return status
    sanitized = dict(status)
    for hidden_key in (
        "active_model_path",
        "active_model_expected_path",
        "skipped_over_limit",
        "last_sync_error",
    ):
        sanitized.pop(hidden_key, None)
    return sanitized


@app.get("/api/live/config", tags=["Live Stream AI Engine"], summary="Xem cấu hình giới hạn phiên động hiện tại")
def get_live_runtime_config(
    auth: AuthContext = Depends(
        require_any_permission(PERM_PPE_CAMERA_READ, PERM_SYSTEM_CONFIG_READ)
    ),
):
    sessions = _list_accessible_sessions(auth)
    active = sum(1 for s in sessions if s.get("status") not in ("stopped", "error"))
    sync_status = _sanitize_sync_status_for_auth(camera_sync_manager.get_status(), auth)
    return {
        "max_sessions": live_engine_manager.get_max_sessions(),
        "active_sessions": active,
        "dispatch_enabled": LIVE_DISPATCH_ENABLED,
        "auto_sync_enabled": config.AI_AUTO_SYNC_ENABLED,
        "sync_interval_s": config.AI_CAMERA_SYNC_INTERVAL_S,
        "offline_jobs_supported": False,
        "sharding": sync_status.get("sharding"),
        "sync": sync_status,
    }


@app.patch("/api/live/config", tags=["Live Stream AI Engine"], summary="Cập nhật nóng cấu hình động AI Live Engine")
async def patch_live_runtime_config(
    req: LiveRuntimeConfigPatchRequest,
    _auth: AuthContext = Depends(require_admin_or_permission(PERM_SYSTEM_CONFIG_MANAGE)),
):
    if req.max_sessions is not None:
        live_engine_manager.set_max_sessions(req.max_sessions)
    sync_status = None
    if req.trigger_sync:
        sync_status = await asyncio.to_thread(camera_sync_manager.sync_once)
    return {
        "status": "updated",
        "max_sessions": live_engine_manager.get_max_sessions(),
        "sync": sync_status,
    }


def _list_accessible_sessions(auth: AuthContext) -> list[dict]:
    should_redact = not (auth.is_internal or auth.is_admin)
    sessions = live_engine_manager.list_sessions(redact_model_path=should_redact)
    if auth.is_internal or auth.is_admin or auth.site_ids is None:
        return sessions
    filtered = []
    for item in sessions:
        sess = live_engine_manager.get_session(item.get("camera_id", ""))
        if sess is not None and can_access_live_session(sess, auth):
            filtered.append(item)
    return filtered


@app.post("/api/live/sync", tags=["Live Stream AI Engine"], summary="Kích hoạt đồng bộ ngay toàn bộ camera ONLINE 24/7 và sự kiện deploy AI model")
async def trigger_live_sync(
    req: Optional[LiveSyncRequest] = Body(default=None),
    auth: AuthContext = Depends(require_admin_or_permission(PERM_PPE_CAMERA_MANAGE)),
):
    model_sync = None
    pre_max_sessions = None
    if req is not None and (
        req.trigger == EVENT_AI_MODEL_DEPLOYED or req.versionId or req.modelPath
    ):
        if not (
            auth.is_internal
            or auth.is_admin
            or auth.has_any_permission((PERM_PPE_MODEL_MANAGE,))
        ):
            raise HTTPException(
                403,
                "Không đủ quyền đồng bộ phiên bản mô hình AI toàn hệ thống (yêu cầu PPE_MODEL_MANAGE hoặc ADMIN)",
            )
        pre_max_sessions = live_engine_manager.get_max_sessions()
        model_sync = await asyncio.to_thread(
            camera_sync_manager.apply_deployed_model_sync,
            version_id=req.versionId,
            version=req.version,
            model_path=req.modelPath,
            models_dir=MODELS_DIR,
            trigger=req.trigger,
            async_reload=True,
        )

    if model_sync and model_sync.get("reloaded_sessions", 0) > 0:
        status = camera_sync_manager.get_status(max_sessions_override=pre_max_sessions)
        sessions = _list_accessible_sessions(auth)
    else:
        status = await asyncio.to_thread(camera_sync_manager.sync_once)
        sessions = _list_accessible_sessions(auth)
    top_status = (
        "reloading"
        if (model_sync and model_sync.get("status") == "reloading")
        else "synced"
    )
    return {
        "status": top_status,
        **_sanitize_sync_status_for_auth(status, auth),
        "model_sync": model_sync,
        "sessions": sessions,
    }


@app.post("/api/live/rules/reload", tags=["Live Stream AI Engine"], summary="Hot-reload có đích cấu hình quy tắc & danh mục theo camera/zone/site")
async def trigger_rules_hot_reload(
    req: Optional[RulesReloadRequest] = Body(default=None),
    _auth: AuthContext = Depends(require_admin_or_permission(PERM_PPE_CAMERA_MANAGE)),
):
    payload = req or RulesReloadRequest()
    result = await asyncio.to_thread(
        camera_sync_manager.reload_rules_targeted,
        site_id=payload.siteId,
        zone_id=payload.zoneId,
        camera_id=payload.cameraId,
        reload_catalog=payload.reloadCatalog,
    )
    return {"status": "reloaded", **result}


@app.post("/api/upload", tags=["Live Stream AI Engine"], summary="Tải lên video test (.mp4/.mov/.avi/.mkv) để chạy AI Live")
async def upload_live_video(
    file: UploadFile = File(...),
    auth: AuthContext = Depends(
        require_any_permission(PERM_PPE_CAMERA_MANAGE, PERM_PPE_MODEL_MANAGE)
    ),
):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in VIDEO_EXT:
        raise HTTPException(
            400,
            f"File không phải video. Hỗ trợ: {', '.join(sorted(VIDEO_EXT))}",
        )

    header = await file.read(64)
    await file.seek(0)
    if not is_valid_video_magic(header):
        raise HTTPException(
            400,
            "Định dạng nội dung file không hợp lệ (không khớp signature video)",
        )

    upload_root = UPLOAD_DIR.resolve()
    upload_root.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    dest = (upload_root / f"{job_id}{suffix}").resolve()
    if not dest.is_relative_to(upload_root):
        raise HTTPException(400, "Đường dẫn file không hợp lệ")

    max_upload_bytes = max(1, int(config.LIVE_UPLOAD_MAX_MB)) * 1024 * 1024
    total_size = 0
    try:
        with open(dest, "wb") as f_out:
            while chunk := await file.read(UPLOAD_CHUNK_SIZE_BYTES):
                total_size += len(chunk)
                if total_size > max_upload_bytes:
                    raise HTTPException(
                        413,
                        f"Dung lượng file vượt quá giới hạn tối đa cho phép ({config.LIVE_UPLOAD_MAX_MB}MB).",
                    )
                f_out.write(chunk)
    except Exception:
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise

    owner_site_id = next(iter(sorted(auth.site_ids))) if auth.site_ids else None
    try:
        record_upload_metadata(
            upload_root,
            dest.name,
            user_id=auth.user_id,
            site_id=owner_site_id,
        )
    except Exception as exc:
        logger.debug("Upload metadata recording skipped: %s", exc)

    try:
        active_sources = {
            str(s.source)
            for s in live_engine_manager.iter_sessions()
            if s.status not in ("stopped", "error") and s.source is not None
        }
        prune_old_uploads(
            upload_root,
            active_sources=active_sources,
            max_files=config.LIVE_UPLOAD_MAX_FILES,
            max_age_hours=config.LIVE_UPLOAD_MAX_AGE_HOURS,
        )
    except Exception as exc:
        logger.debug("Upload cleanup skipped: %s", exc)

    return {
        "job_id": job_id,
        "filename": dest.name,
        "size_mb": round(total_size / (1024 * 1024), 2),
    }


def _needs_internal_camera_lookup(source: Optional[str]) -> bool:
    if not source:
        return True
    s = source.strip()
    return "***" in s or "%2A%2A%2A" in s.upper()


@app.post("/api/live/start", tags=["Live Stream AI Engine"], summary="Khởi chạy phiên AI trực tiếp (hỗ trợ tra cứu M2M cho camera đã đăng ký)")
async def start_production_live(
    req: ProductionLiveStartRequest,
    auth: AuthContext = Depends(require_any_permission(PERM_PPE_CAMERA_MANAGE)),
):
    resolved_site_id: Optional[str] = None
    resolved_cam_uuid: Optional[str] = None
    resolved_cam_code: str = req.camera_id
    resolved_roi = req.roi_polygons
    source_val: object = None
    logical_source_val: Optional[str] = None
    trusted_media_flag = False
    managed_flag = False
    dispatch_flag = False
    eff_confirm_s = req.confirmation_duration_s
    eff_confirm_vest_s = req.confirmation_duration_vest_s
    eff_confirm_restricted_s = req.confirmation_duration_restricted_s
    eff_cooldown_s = req.cooldown_s
    eff_confidence = req.confidence_threshold
    eff_no_helmet = req.enable_no_helmet
    eff_no_vest = req.enable_no_vest
    eff_restricted = req.enable_restricted_area
    eff_rule_configs = parse_live_rule_configs_input(req.rule_configs)
    eff_config_version = 1
    eff_zone_id: Optional[str] = None
    eff_model_override_path: Optional[str] = None
    eff_model_override_id: Optional[str] = None
    eff_model_override = False
    eff_model_caps: Optional[dict] = None

    if _needs_internal_camera_lookup(req.source):
        cam = await asyncio.to_thread(
            lookup_internal_camera_sync,
            req.camera_uuid,
            req.camera_id,
        )
        if not cam or not cam.get("streamUrl"):
            raise HTTPException(
                404,
                f"Không thể tra cứu URL luồng gốc cho camera {req.camera_id} từ Camera Service",
            )
        resolved_site_id = str(cam.get("siteId") or "") or None
        if not auth.can_access_site(resolved_site_id):
            raise HTTPException(
                403,
                "Bạn không có quyền khởi chạy camera thuộc công trường này",
            )
        raw_cam_source = str(cam["streamUrl"]).strip()
        logical_source_val = raw_cam_source
        media_file_id = parse_camera_media_file_id(raw_cam_source)
        if media_file_id:
            presigned = await asyncio.to_thread(
                resolve_media_video_presigned_url_sync,
                media_file_id,
                resolved_site_id,
            )
            if not presigned:
                raise HTTPException(
                    502,
                    "Không thể lấy presigned URL cho video riêng tư của camera",
                )
            source_val = presigned
            trusted_media_flag = True
        else:
            if raw_cam_source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
                try:
                    validate_stream_url_safety(
                        raw_cam_source,
                        allowed_rtsp_hosts=LIVE_ALLOWED_RTSP_HOSTS,
                        allowed_rtsp_cidrs=list(getattr(config, "LIVE_ALLOWED_RTSP_CIDRS", []) or []),
                    )
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            source_val = raw_cam_source
        resolved_cam_code = str(cam.get("code") or req.camera_id)
        resolved_cam_uuid = str(cam.get("id") or req.camera_uuid or "") or None
        managed_flag = bool(resolved_site_id)
        dispatch_flag = LIVE_DISPATCH_ENABLED

        rules = await asyncio.to_thread(
            fetch_effective_rules_sync,
            resolved_cam_uuid,
            resolved_site_id,
        )
        if resolved_roi is None:
            resolved_roi = _extract_roi_polygons_from_config(
                cam.get("config"),
                extra_restricted_areas=(
                    getattr(rules, "restricted_areas", None)
                    if rules is not None
                    else None
                ),
            )
        if rules is not None:
            eff_confirm_s = float(rules.helmet_confirmation_s)
            eff_confirm_vest_s = float(rules.vest_confirmation_s)
            raw_restricted_confirm = getattr(rules, "restricted_area_confirmation_s", None)
            eff_confirm_restricted_s = float(
                raw_restricted_confirm if raw_restricted_confirm is not None else eff_confirm_s
            )
            eff_cooldown_s = float(rules.cooldown_s)
            eff_confidence = float(rules.confidence)
            eff_no_helmet = bool(rules.enable_no_helmet)
            eff_no_vest = bool(rules.enable_no_vest)
            eff_restricted = bool(rules.enable_restricted_area)
            if eff_rule_configs is None:
                eff_rule_configs = rules.rule_configs
            eff_config_version = getattr(rules, "config_version", 1)
            eff_zone_id = getattr(rules, "zone_id", None) or cam.get("zoneId")
            eff_model_caps = getattr(rules, "model_capabilities", None)
            override_path = _resolve_safe_local_model_path(getattr(rules, "model_path", None), MODELS_DIR)
            if override_path is not None:
                eff_model_override_path = override_path
                eff_model_override_id = getattr(rules, "model_version_id", None)
                eff_model_override = True
    else:
        if (
            not auth.is_internal
            and not auth.is_admin
            and auth.site_ids is not None
            and len(auth.site_ids) == 0
            and not auth.has_any_permission((PERM_PPE_MODEL_MANAGE,))
        ):
            raise HTTPException(
                403,
                "Tài khoản chưa được gán công trường để khởi chạy nguồn video độc lập",
            )
        existing_sess = live_engine_manager.get_session(req.camera_id)
        if existing_sess is not None and not can_access_live_session(existing_sess, auth):
            raise HTTPException(
                403,
                "Bạn không có quyền ghi đè phiên camera thuộc công trường khác",
            )
        media_file_id = parse_camera_media_file_id(req.source)
        if media_file_id:
            info = await asyncio.to_thread(
                resolve_media_video_presign_info_sync,
                media_file_id,
                None,
            )
            media_stream_url = pick_media_video_stream_url(info) if info else None
            if not info or not media_stream_url:
                raise HTTPException(
                    404,
                    "Không tìm thấy video camera riêng tư hoặc không thể tạo presigned URL",
                )
            file_site_id = str(info.get("siteId") or "") or None
            if not auth.can_access_site(file_site_id):
                raise HTTPException(
                    403,
                    "Bạn không có quyền khởi chạy video thuộc công trường khác",
                )
            source_val = media_stream_url
            logical_source_val = str(req.source or "").strip()
            trusted_media_flag = True
            resolved_site_id = file_site_id
        else:
            source_val = resolve_live_source(
                req.source or "",
                upload_dir=UPLOAD_DIR,
                allowed_rtsp_hosts=LIVE_ALLOWED_RTSP_HOSTS,
                allow_http_streams=config.LIVE_ALLOW_HTTP_STREAMS,
            )
            if isinstance(source_val, str):
                try:
                    resolved_src_path = Path(source_val).resolve()
                    if resolved_src_path.is_relative_to(UPLOAD_DIR.resolve()):
                        if not can_access_uploaded_file(resolved_src_path.name, UPLOAD_DIR, auth):
                            raise HTTPException(
                                403,
                                "Bạn không có quyền sử dụng video đã tải lên của công trường khác",
                            )
                except OSError:
                    pass
            if auth.site_ids:
                resolved_site_id = next(iter(sorted(auth.site_ids)))

    explicit_model_path = resolve_model_path(req.model, MODELS_DIR)
    model_path: Optional[str] = None
    active_mv_id: Optional[str] = None
    model_override_flag = False
    if explicit_model_path:
        model_path = explicit_model_path
        active_mv_id = None
        model_override_flag = True
    elif eff_model_override_path:
        model_path = eff_model_override_path
        active_mv_id = eff_model_override_id
        model_override_flag = eff_model_override
    else:
        model_path = camera_sync_manager.active_model_path
        active_mv_id = camera_sync_manager.loaded_model_version_id
        model_override_flag = False

    validated_aux = None
    if req.auxiliary_models is not None:
        try:
            validated_aux = parse_auxiliary_models_spec(
                req.auxiliary_models,
                models_dir=MODELS_DIR,
                strict=True,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    try:
        session = await asyncio.to_thread(
            live_engine_manager.start_session,
            camera_id=resolved_cam_code,
            camera_uuid=resolved_cam_uuid,
            source=source_val,
            logical_source=logical_source_val,
            trusted_internal_media=trusted_media_flag,
            site_id=resolved_site_id,
            zone_id=eff_zone_id,
            model_path=model_path,
            model_version_id=active_mv_id,
            model_override=model_override_flag,
            model_capabilities=eff_model_caps,
            target_fps=req.target_fps,
            ai_fps=req.ai_fps,
            roi_polygons=resolved_roi,
            confirmation_duration_s=eff_confirm_s,
            confirmation_duration_vest_s=eff_confirm_vest_s,
            confirmation_duration_restricted_s=eff_confirm_restricted_s,
            cooldown_s=eff_cooldown_s,
            confidence_threshold=eff_confidence,
            enable_no_helmet=eff_no_helmet,
            enable_no_vest=eff_no_vest,
            enable_restricted_area=eff_restricted,
            rule_configs=eff_rule_configs,
            config_version=eff_config_version,
            enable_scene_cut=req.enable_scene_cut,
            dispatch_enabled=dispatch_flag,
            auto_reconnect=req.auto_reconnect,
            loop_on_eof=req.loop_on_eof,
            managed=managed_flag,
            owner_user_id=auth.user_id,
            owner_site_id=resolved_site_id,
            auxiliary_models=validated_aux,
        )
        if not managed_flag and req.camera_uuid:
            session._sync_camera_uuid = str(req.camera_uuid)
        session.owner_user_id = auth.user_id
        session.owner_site_id = resolved_site_id
    except LiveSessionLimitError as e:
        raise HTTPException(429, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))

    return {
        "status": "started",
        "camera_id": session.camera_id,
        "camera_uuid": session.camera_uuid,
        "site_id": session.site_id,
        "target_fps": session.target_fps,
        "ai_fps": session.ai_fps,
        "dispatch_enabled": session.dispatch_enabled,
        "max_sessions": live_engine_manager.get_max_sessions(),
    }


def _capture_single_frame_jpeg(
    source: object,
    *,
    trusted_internal_media: bool = False,
    quality: int = 85,
) -> Optional[bytes]:
    """Mở nguồn video/stream một lần, chụp khung hình rõ đầu tiên (tránh frame đen đầu video) và đóng ngay."""
    reader = (
        VideoReader(source, trusted_internal_media=True)
        if trusted_internal_media
        else VideoReader(source)
    )
    chosen_frame: Optional[np.ndarray] = None
    try:
        with reader:
            for idx, (_fnum, frame) in enumerate(reader):
                if frame is None or frame.size == 0:
                    continue
                if chosen_frame is None:
                    chosen_frame = frame.copy()
                if float(frame.mean()) > 8.0 or idx >= 4:
                    chosen_frame = frame.copy()
                    break
    finally:
        reader.release()

    if chosen_frame is None or chosen_frame.size == 0:
        return None
    safe_q = max(40, min(95, int(quality)))
    ok, buf = cv2.imencode(".jpg", chosen_frame, [cv2.IMWRITE_JPEG_QUALITY, safe_q])
    return buf.tobytes() if ok else None


@app.get("/api/live/{camera_id}/snapshot", tags=["Live Stream AI Engine"], summary="Chụp 1 khung hình gốc (JPEG) của camera để làm nền vẽ Vùng cấm")
async def get_production_live_snapshot(
    camera_id: SafeId,
    camera_uuid: Optional[SafeId] = Query(default=None),
    source: Optional[Annotated[str, StringConstraints(max_length=LIVE_SOURCE_MAX_LEN)]] = Query(default=None),
    auth: AuthContext = Depends(require_any_permission(PERM_PPE_CAMERA_READ)),
):
    trimmed_source = source.strip() if isinstance(source, str) and source.strip() else None
    running_sess = live_engine_manager.get_session(camera_id)
    if (
        running_sess is not None
        and running_sess.status in ("running", "initializing")
        and (
            trimmed_source is None
            or trimmed_source == getattr(running_sess, "logical_source", None)
        )
    ):
        if not can_access_live_session(running_sess, auth):
            raise HTTPException(403, "Bạn không có quyền truy cập khung hình camera thuộc công trường này")
        cached_jpeg = running_sess.get_raw_snapshot_jpeg()
        if cached_jpeg:
            return Response(
                content=cached_jpeg,
                media_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )

    source_val: object = None
    trusted_media_flag = False
    if _needs_internal_camera_lookup(trimmed_source):
        cam = await asyncio.to_thread(
            lookup_internal_camera_sync,
            camera_uuid,
            camera_id,
        )
        if not cam or not cam.get("streamUrl"):
            raise HTTPException(
                404,
                f"Không thể tra cứu URL luồng gốc cho camera {camera_id} từ Camera Service",
            )
        resolved_site_id = str(cam.get("siteId") or "") or None
        if not auth.can_access_site(resolved_site_id):
            raise HTTPException(403, "Bạn không có quyền truy cập camera thuộc công trường này")
        raw_cam_source = str(cam["streamUrl"]).strip()
        media_file_id = parse_camera_media_file_id(raw_cam_source)
        if media_file_id:
            presigned = await asyncio.to_thread(
                resolve_media_video_presigned_url_sync,
                media_file_id,
                resolved_site_id,
            )
            if not presigned:
                raise HTTPException(502, "Không thể lấy presigned URL cho video riêng tư của camera")
            source_val = presigned
            trusted_media_flag = True
        else:
            if raw_cam_source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
                try:
                    validate_stream_url_safety(
                        raw_cam_source,
                        allowed_rtsp_hosts=LIVE_ALLOWED_RTSP_HOSTS,
                        allowed_rtsp_cidrs=list(getattr(config, "LIVE_ALLOWED_RTSP_CIDRS", []) or []),
                    )
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            source_val = raw_cam_source
    else:
        media_file_id = parse_camera_media_file_id(trimmed_source or "")
        if media_file_id:
            info = await asyncio.to_thread(
                resolve_media_video_presign_info_sync,
                media_file_id,
                None,
            )
            media_stream_url = pick_media_video_stream_url(info) if info else None
            if not info or not media_stream_url:
                raise HTTPException(404, "Không tìm thấy video camera riêng tư hoặc không thể tạo presigned URL")
            file_site_id = str(info.get("siteId") or "") or None
            if not auth.can_access_site(file_site_id):
                raise HTTPException(403, "Bạn không có quyền truy cập video thuộc công trường khác")
            source_val = media_stream_url
            trusted_media_flag = True
        else:
            source_val = resolve_live_source(
                trimmed_source or "",
                upload_dir=UPLOAD_DIR,
                allowed_rtsp_hosts=LIVE_ALLOWED_RTSP_HOSTS,
                allow_http_streams=config.LIVE_ALLOW_HTTP_STREAMS,
            )
            if isinstance(source_val, str):
                try:
                    resolved_src_path = Path(source_val).resolve()
                    if resolved_src_path.is_relative_to(UPLOAD_DIR.resolve()):
                        if not can_access_uploaded_file(resolved_src_path.name, UPLOAD_DIR, auth):
                            raise HTTPException(403, "Bạn không có quyền sử dụng video đã tải lên của công trường khác")
                except OSError:
                    pass

    try:
        jpeg_bytes = await asyncio.to_thread(
            _capture_single_frame_jpeg,
            source_val,
            trusted_internal_media=trusted_media_flag,
        )
    except VideoSourceError as exc:
        raise HTTPException(502, f"Không thể trích khung hình từ nguồn camera: {mask_source(str(exc))}") from exc

    if not jpeg_bytes:
        raise HTTPException(502, "Không đọc được khung hình hợp lệ từ nguồn camera")

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


app.include_router(
    create_common_live_router(
        models_dir=MODELS_DIR,
        upload_dir=UPLOAD_DIR,
        enforce_auth=True,
        include_snapshot=False,
    )
)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
