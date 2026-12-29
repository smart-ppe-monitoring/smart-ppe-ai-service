"""
Shared Live Stream & Model API Helpers/Router cho smart-ppe-ai-service.
Dùng chung bởi production server (app/server.py) và Test-UI sandbox (test-ui/server.py).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import threading
import time
from typing import Annotated, Any, Callable, List, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.background import BackgroundTask

from app import config
from app.auth import (
    AuthContext,
    PERM_PPE_CAMERA_MANAGE,
    PERM_PPE_CAMERA_READ,
    PERM_PPE_INCIDENT_READ,
    PERM_PPE_MODEL_MANAGE,
    PERM_PPE_MODEL_READ,
    require_any_permission,
)
from app.detection.multi_model import parse_auxiliary_models_spec
from app.live_engine import (
    MAX_ROI_POINTS,
    MAX_ROI_POLYGONS,
    get_evidence_owner,
    live_engine_manager,
)
from app.rules.catalog import EffectiveRuleConfig, rule_catalog_registry
from app.video.stream_security import (
    _BLOCKED_STREAM_HOSTS,
    _CLOUD_METADATA_IPV6,
    _ZERO_NET_IPV4,
    _is_blocked_stream_host,
    _is_dangerous_ip,
)
from app.video.video_reader import is_youtube_url

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
UPLOAD_META_FILENAME = ".uploads_meta.json"
_UPLOAD_META_LOCK = threading.Lock()
UPLOAD_CHUNK_SIZE_BYTES = 1024 * 1024
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")
EVIDENCE_FILE_RE = re.compile(r"^[0-9a-f]{12}(?:_ref|_raw)?\.jpg$")

LIVE_SOURCE_MAX_LEN = 2048
LIVE_MAX_WEBCAM_INDEX = 9
LIVE_ALLOWED_STREAM_SCHEMES = {"rtsp", "rtsps"}

SafeId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
RoiCoord = Annotated[float, Field(ge=0, le=10000, allow_inf_nan=False)]
RoiPoint = Annotated[List[RoiCoord], Field(min_length=2, max_length=2)]
RoiPolygon = Annotated[List[RoiPoint], Field(min_length=3, max_length=MAX_ROI_POINTS)]
RoiPolygons = Annotated[List[RoiPolygon], Field(max_length=MAX_ROI_POLYGONS)]
Fps = Annotated[float, Field(ge=1.0, le=60.0, allow_inf_nan=False)]
ConfirmSeconds = Annotated[float, Field(ge=0.5, le=60.0, allow_inf_nan=False)]


class LiveRuleScheduleInput(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    days_of_week: List[Annotated[int, Field(ge=0, le=6)]] = Field(default_factory=list, alias="daysOfWeek")
    start_time: Annotated[str, StringConstraints(pattern=r"^\d{2}:\d{2}$")] = Field(alias="startTime")
    end_time: Annotated[str, StringConstraints(pattern=r"^\d{2}:\d{2}$")] = Field(alias="endTime")
    timezone: Annotated[str, StringConstraints(min_length=1, max_length=64)] = "Asia/Ho_Chi_Minh"


class LiveRuleConfigInput(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    code: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]{1,63}$")]
    enabled: Optional[bool] = None
    confirmation_seconds: Optional[ConfirmSeconds] = Field(default=None, alias="confirmationSeconds")
    cooldown_seconds: Optional[Annotated[float, Field(ge=1.0, le=3600.0, allow_inf_nan=False)]] = Field(
        default=None, alias="cooldownSeconds"
    )
    min_confidence: Optional[Annotated[float, Field(ge=0.05, le=1.0, allow_inf_nan=False)]] = Field(
        default=None, alias="minConfidence"
    )
    severity_override: Optional[Annotated[str, StringConstraints(pattern=r"^(LOW|MEDIUM|HIGH|CRITICAL)$")]] = Field(
        default=None, alias="severityOverride"
    )
    schedules: Optional[List[LiveRuleScheduleInput]] = None
    extra_params: Optional[dict[str, Any]] = Field(default=None, alias="extraParams")


def parse_live_rule_configs_input(
    items: Optional[List[LiveRuleConfigInput]],
) -> Optional[List[EffectiveRuleConfig]]:
    if items is None:
        return None
    out: List[EffectiveRuleConfig] = []
    for item in items:
        raw = item.model_dump(by_alias=True, exclude_none=True)
        parsed = rule_catalog_registry.parse_effective_rule_item(raw)
        if parsed is not None:
            out.append(parsed)
    return out


class LiveStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    camera_id: SafeId = "CAM-01"
    source: Annotated[str, StringConstraints(min_length=1, max_length=LIVE_SOURCE_MAX_LEN)]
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
    enable_scene_cut: bool = True
    rule_configs: Optional[List[LiveRuleConfigInput]] = None
    auxiliary_models: Optional[List[dict[str, Any]]] = None


class LiveConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_fps: Optional[Fps] = None
    ai_fps: Optional[Fps] = None
    roi_polygons: Optional[RoiPolygons] = None
    enable_no_helmet: Optional[bool] = None
    enable_no_vest: Optional[bool] = None
    enable_restricted_area: Optional[bool] = None
    enable_scene_cut: Optional[bool] = None
    confirmation_duration_s: Optional[ConfirmSeconds] = None
    confirmation_duration_vest_s: Optional[ConfirmSeconds] = None
    confirmation_duration_restricted_s: Optional[ConfirmSeconds] = None
    cooldown_s: Optional[Annotated[float, Field(ge=1.0, le=3600.0, allow_inf_nan=False)]] = None
    confidence_threshold: Optional[Annotated[float, Field(ge=0.05, le=1.0, allow_inf_nan=False)]] = None
    rule_configs: Optional[List[LiveRuleConfigInput]] = None
    auxiliary_models: Optional[List[dict[str, Any]]] = None


def resolve_live_source(
    raw: str,
    upload_dir: Path,
    allowed_rtsp_hosts: Optional[set[str]] = None,
    allow_http_streams: bool = False,
):
    """Allowlist kiểm soát nguồn video hợp lệ, chặn đọc file tùy ý / SSRF qua FFmpeg."""
    src = raw.strip()
    if any(ord(c) < 0x20 for c in src):
        raise HTTPException(400, "Nguồn video chứa ký tự không hợp lệ")

    # 1. Webcam index
    if src.isdigit():
        idx = int(src)
        if idx > LIVE_MAX_WEBCAM_INDEX:
            raise HTTPException(400, "Chỉ số webcam không hợp lệ")
        return idx

    # 2. Video đã upload (theo job_id hoặc tên file)
    stem, dot, ext = src.partition(".")
    if upload_dir.exists() and JOB_ID_RE.match(stem) and (not dot or f".{ext.lower()}" in VIDEO_EXT):
        candidates = [upload_dir / src] if dot else [upload_dir / f"{stem}{e}" for e in sorted(VIDEO_EXT)]
        for cand in candidates:
            resolved = cand.resolve()
            if resolved.is_relative_to(upload_dir.resolve()) and resolved.is_file():
                return str(resolved)

    # 3. YouTube
    if is_youtube_url(src):
        return src

    # 4. RTSP / optional HTTP stream
    try:
        parsed = urlparse(src)
    except ValueError:
        parsed = None

    allowed_schemes = set(LIVE_ALLOWED_STREAM_SCHEMES)
    if allow_http_streams:
        allowed_schemes.update({"http", "https"})

    if parsed and parsed.scheme.lower() in allowed_schemes and parsed.hostname:
        scheme_lower = parsed.scheme.lower()
        is_rtsp = scheme_lower in LIVE_ALLOWED_STREAM_SCHEMES
        host_norm = parsed.hostname.strip().lower().rstrip(".")
        if is_rtsp and allowed_rtsp_hosts:
            if host_norm not in allowed_rtsp_hosts:
                raise HTTPException(400, "Host RTSP không nằm trong danh sách cho phép")
        if _is_blocked_stream_host(
            host_norm,
            allowed_rtsp_hosts=allowed_rtsp_hosts if is_rtsp else None,
            allowed_rtsp_cidrs=list(getattr(config, "LIVE_ALLOWED_RTSP_CIDRS", []) or []) if is_rtsp else None,
        ):
            raise HTTPException(400, "Host nguồn video bị chặn theo chính sách chống SSRF")
        return src

    raise HTTPException(
        400,
        "Nguồn video không được hỗ trợ. Chỉ chấp nhận: chỉ số webcam, job_id video đã upload, "
        "URL YouTube hoặc URL rtsp(s)://",
    )


def resolve_model_path(model_name: Optional[str], models_dir: Path) -> Optional[str]:
    if not model_name:
        return None
    model_cand = (models_dir / Path(model_name).name).resolve()
    if (
        not model_cand.exists()
        or not model_cand.is_relative_to(models_dir.resolve())
        or model_cand.suffix.lower() not in (".pt", ".onnx")
    ):
        raise HTTPException(400, f"Mô hình không hợp lệ hoặc không tồn tại: {model_name}")
    return str(model_cand)


def scan_models_from_disk(models_dir: Path) -> list[dict]:
    available = []
    if models_dir.exists():
        weight_files = [
            p
            for p in models_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in (".pt", ".onnx")
            and p.stat().st_size > 1000
        ]
        names = {p.name for p in weight_files}
        configured_name = Path(config.YOLO_MODEL_PATH).name if config.YOLO_MODEL_PATH else ""
        if configured_name in names:
            default_name = configured_name
        elif "yolo11s_joint_phase3.pt" in names:
            default_name = "yolo11s_joint_phase3.pt"
        else:
            default_name = ""

        for p in weight_files:
            available.append({
                "name": p.stem,
                "path": f"models/{p.name}",
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                "is_default": p.name == default_name,
            })
    available.sort(key=lambda x: (not x["is_default"], x["name"]))
    return available


def load_upload_metadata(upload_dir: Path) -> dict[str, dict[str, Any]]:
    meta_path = upload_dir / UPLOAD_META_FILENAME
    with _UPLOAD_META_LOCK:
        if not meta_path.is_file():
            return {}
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}


def _write_upload_metadata_unlocked(upload_dir: Path, data: dict[str, dict[str, Any]]) -> None:
    meta_path = upload_dir / UPLOAD_META_FILENAME
    upload_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = upload_dir / f"{UPLOAD_META_FILENAME}.tmp"
    tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(meta_path)


def record_upload_metadata(
    upload_dir: Path,
    filename: str,
    *,
    user_id: Optional[str],
    site_id: Optional[str],
) -> None:
    with _UPLOAD_META_LOCK:
        meta_path = upload_dir / UPLOAD_META_FILENAME
        data: dict[str, dict[str, Any]] = {}
        if meta_path.is_file():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        data[filename] = {
            "user_id": user_id,
            "site_id": site_id,
            "uploaded_at": time.time(),
        }
        _write_upload_metadata_unlocked(upload_dir, data)


def can_access_uploaded_file(
    filename: str,
    upload_dir: Path,
    auth: Optional[AuthContext],
    *,
    meta_map: Optional[dict[str, dict[str, Any]]] = None,
) -> bool:
    if auth is None or auth.is_internal or auth.is_admin or auth.site_ids is None:
        return True
    resolved_meta = meta_map if meta_map is not None else load_upload_metadata(upload_dir)
    entry = resolved_meta.get(filename)
    if not isinstance(entry, dict):
        # Legacy upload chưa có metadata -> chỉ ADMIN/INTERNAL được thấy
        return False
    owner_uid = entry.get("user_id")
    owner_sid = entry.get("site_id")
    if owner_uid and owner_uid == auth.user_id:
        return True
    if owner_sid and auth.can_access_site(str(owner_sid)):
        return True
    return False


def scan_uploaded_videos(upload_dir: Path) -> list[dict]:
    videos = []
    if upload_dir.exists():
        for p in sorted(upload_dir.glob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXT and p.stat().st_size > 10000:
                videos.append({
                    "filename": p.name,
                    "stem": p.stem,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                })
    return videos


def is_valid_video_magic(header: bytes) -> bool:
    """Validate initial header bytes against known video container signatures (MP4, MOV, AVI, MKV)."""
    if len(header) < 12:
        return False
    # MP4 / M4V / MOV (ISOBMFF / QuickTime boxes: ftyp, moov, mdat, wide, skip, free)
    if header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"skip", b"free"):
        return True
    # QuickTime box lengths with qt brand at offset 4
    if header[:4] in (b"\x00\x00\x00\x14", b"\x00\x00\x00\x20") and header[4:8] in (b"ftyp", b"qt  "):
        return True
    # AVI (RIFF ... AVI  / AVIX)
    if header[:4] == b"RIFF" and header[8:12] in (b"AVI ", b"AVIX"):
        return True
    # Matroska MKV / WebM (EBML header \x1a\x45\xdf\xa3)
    if header[:4] == b"\x1a\x45\xdf\xa3":
        return True
    return False


def prune_old_uploads(
    upload_dir: Path,
    *,
    active_sources: Optional[set[str]] = None,
    max_files: int = 20,
    max_age_hours: float = 72.0,
) -> int:
    """Dọn bớt video upload cũ ngoài giới hạn số lượng/tuổi, luôn giữ file đang phát live."""
    if not upload_dir.exists():
        return 0

    resolved_root = upload_dir.resolve()
    active_tokens: set[str] = set()
    for src in active_sources or set():
        cleaned = str(src).strip()
        if not cleaned:
            continue
        active_tokens.add(cleaned)
        try:
            src_path = Path(cleaned)
            active_tokens.add(src_path.name)
            active_tokens.add(src_path.stem)
            if src_path.exists():
                active_tokens.add(str(src_path.resolve()))
        except OSError:
            pass

    entries: list[tuple[float, Path]] = []
    for entry in upload_dir.iterdir():
        if not entry.is_file() or entry.suffix.lower() not in VIDEO_EXT:
            continue
        try:
            resolved_entry = str(entry.resolve())
        except OSError:
            resolved_entry = str(entry)
        if (
            resolved_entry in active_tokens
            or entry.name in active_tokens
            or entry.stem in active_tokens
        ):
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        entries.append((mtime, entry))

    entries.sort(key=lambda item: item[0], reverse=True)
    file_cap = max(1, int(max_files))
    age_limit_s = float(max_age_hours) * 3600.0 if max_age_hours > 0 else 0.0
    now = time.time()
    removed = 0

    for idx, (mtime, entry) in enumerate(entries):
        over_cap = idx >= file_cap
        expired = age_limit_s > 0 and (now - mtime) > age_limit_s
        if over_cap or expired:
            try:
                resolved = entry.resolve()
                if resolved.is_relative_to(resolved_root):
                    resolved.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                pass
    try:
        with _UPLOAD_META_LOCK:
            meta_path = upload_dir / UPLOAD_META_FILENAME
            if meta_path.is_file():
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    existing_names = {
                        p.name
                        for p in upload_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in VIDEO_EXT
                    }
                    filtered_meta: dict[str, dict[str, Any]] = {
                        str(k): v
                        for k, v in raw.items()
                        if k in existing_names and isinstance(v, dict)
                    }
                    if len(filtered_meta) != len(raw):
                        _write_upload_metadata_unlocked(upload_dir, filtered_meta)
    except Exception:
        pass
    return removed


def can_access_live_session(session: Any, auth: Optional[AuthContext]) -> bool:
    """Kiểm tra quyền truy cập một phiên Live theo site_id hoặc người tạo phiên test."""
    if auth is None or auth.is_internal or auth.is_admin or auth.site_ids is None:
        return True
    if getattr(session, "managed", False):
        return auth.can_access_site(getattr(session, "site_id", None))
    owner_uid = getattr(session, "owner_user_id", None)
    owner_sid = getattr(session, "owner_site_id", None)
    if owner_uid is not None:
        if owner_uid == auth.user_id:
            return True
        if owner_sid and auth.can_access_site(owner_sid):
            return True
        return False
    return auth.can_access_site(getattr(session, "site_id", None))


def _assert_session_access(
    session: Any,
    auth: Optional[AuthContext],
    enforce_auth: bool,
) -> None:
    if not enforce_auth:
        return
    if not can_access_live_session(session, auth):
        raise HTTPException(
            403,
            "Bạn không có quyền truy cập hoặc điều khiển camera thuộc công trường này",
        )


def _noop_auth() -> Optional[AuthContext]:
    return None


def create_common_live_router(
    models_dir: Path,
    upload_dir: Path,
    after_config_fn: Optional[Callable[[], Any]] = None,
    enforce_auth: bool = False,
    include_snapshot: bool = True,
) -> APIRouter:
    """Router chứa các endpoint vận hành Live Engine & Models dùng chung."""
    router = APIRouter()

    model_read_dep = (
        require_any_permission(PERM_PPE_CAMERA_READ, PERM_PPE_MODEL_READ)
        if enforce_auth
        else _noop_auth
    )
    camera_read_dep = (
        require_any_permission(PERM_PPE_CAMERA_READ)
        if enforce_auth
        else _noop_auth
    )
    video_list_read_dep = (
        require_any_permission(
            PERM_PPE_CAMERA_READ,
            PERM_PPE_MODEL_READ,
            PERM_PPE_MODEL_MANAGE,
        )
        if enforce_auth
        else _noop_auth
    )
    camera_manage_dep = (
        require_any_permission(PERM_PPE_CAMERA_MANAGE)
        if enforce_auth
        else _noop_auth
    )
    evidence_read_dep = (
        require_any_permission(PERM_PPE_CAMERA_READ, PERM_PPE_INCIDENT_READ)
        if enforce_auth
        else _noop_auth
    )

    @router.get("/api/models", tags=["Model Management"], summary="Liệt kê các mô hình YOLO (.pt) khả dụng")
    async def list_models(_auth: Optional[AuthContext] = Depends(model_read_dep)):
        return await asyncio.to_thread(scan_models_from_disk, models_dir)

    @router.get("/api/live/videos", tags=["Live Stream AI Engine"], summary="Danh sách video trong uploads/ sẵn sàng phát trực tiếp")
    async def list_live_videos(auth: Optional[AuthContext] = Depends(video_list_read_dep)):
        items = await asyncio.to_thread(scan_uploaded_videos, upload_dir)
        if enforce_auth and auth is not None:
            meta_map = await asyncio.to_thread(load_upload_metadata, upload_dir)
            return [
                item
                for item in items
                if can_access_uploaded_file(
                    str(item.get("filename") or ""),
                    upload_dir,
                    auth,
                    meta_map=meta_map,
                )
            ]
        return items

    @router.get("/api/live/{camera_id}/stream", tags=["Live Stream AI Engine"], summary="Phát luồng MJPEG trực tiếp")
    async def get_live_stream(
        camera_id: str,
        request: Request,
        auth: Optional[AuthContext] = Depends(camera_read_dep),
    ):
        session = live_engine_manager.get_session(camera_id)
        if not session:
            raise HTTPException(404, f"Không tìm thấy phiên phát cho camera {camera_id}")
        _assert_session_access(session, auth, enforce_auth)
        max_viewers = max(1, int(getattr(config, "LIVE_MAX_VIEWERS_PER_CAMERA", 8)))
        if not session.acquire_viewer(max_viewers=max_viewers):
            raise HTTPException(
                429,
                f"Camera {camera_id} đã đạt giới hạn {max_viewers} người xem đồng thời",
            )
        token_exp = getattr(auth, "token_exp", None) if auth is not None else None
        release_lock = threading.Lock()
        released = False

        def release_once() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            session.release_viewer()

        return StreamingResponse(
            session.generate_mjpeg_async(
                request=request,
                token_exp=token_exp,
                slot_acquired=True,
                on_release=release_once,
            ),
            media_type="multipart/x-mixed-replace; boundary=frame",
            background=BackgroundTask(release_once),
        )

    @router.get("/api/live/{camera_id}/stats", tags=["Live Stream AI Engine"], summary="Lấy số liệu thời gian thực")
    def get_live_stats(camera_id: str, auth: Optional[AuthContext] = Depends(camera_read_dep)):
        session = live_engine_manager.get_session(camera_id)
        if not session:
            raise HTTPException(404, f"Không tìm thấy phiên phát cho camera {camera_id}")
        _assert_session_access(session, auth, enforce_auth)
        raw_active_cfg = (
            session.get_active_config()
            if callable(getattr(session, "get_active_config", None))
            else {
                "model_path": getattr(session, "model_path", None),
                "target_fps": getattr(session, "target_fps", None),
                "ai_fps": getattr(session, "ai_fps", None),
                "confidence_threshold": getattr(session, "confidence_threshold", None),
                "confirmation_duration_s": getattr(session, "confirmation_duration_s", None),
                "confirmation_duration_vest_s": getattr(session, "confirmation_duration_vest_s", None),
                "confirmation_duration_restricted_s": getattr(session, "confirmation_duration_restricted_s", None),
                "cooldown_s": getattr(session, "cooldown_s", None),
                "enable_no_helmet": getattr(session, "enable_no_helmet", None),
                "enable_no_vest": getattr(session, "enable_no_vest", None),
                "enable_restricted_area": getattr(session, "enable_restricted_area", None),
                "enable_scene_cut": getattr(session, "enable_scene_cut", None),
            }
        )
        should_redact_model_path = (
            enforce_auth
            and auth is not None
            and not (auth.is_internal or auth.is_admin)
        )
        active_config = dict(raw_active_cfg) if isinstance(raw_active_cfg, dict) else raw_active_cfg
        if (
            should_redact_model_path
            and isinstance(active_config, dict)
            and active_config.get("model_path")
        ):
            active_config["model_path"] = Path(str(active_config["model_path"])).name

        stats_snapshot = (
            session.get_stats_snapshot()
            if callable(getattr(session, "get_stats_snapshot", None))
            else {
                "metrics": getattr(session, "metrics", {}),
                "recent_violations": getattr(session, "recent_violations", []),
            }
        )
        return {
            "camera_id": session.camera_id,
            "camera_uuid": session.camera_uuid,
            "site_id": session.site_id,
            "status": session.status,
            "managed": session.managed,
            "dispatch_enabled": bool(getattr(session, "dispatch_enabled", False)),
            "model_path": (
                Path(str(session.model_path)).name
                if should_redact_model_path and session.model_path
                else session.model_path
            ),
            "model_version_id": session.model_version_id,
            "reconnect_count": session.reconnect_count,
            "active_viewers": getattr(session, "active_viewers", 0),
            "error": session.error_message,
            "metrics": stats_snapshot["metrics"],
            "active_config": active_config,
            "recent_violations": stats_snapshot["recent_violations"],
        }

    @router.patch("/api/live/{camera_id}/config", tags=["Live Stream AI Engine"], summary="Cập nhật cấu hình nóng")
    def update_live_config(
        camera_id: str,
        req: LiveConfigUpdateRequest,
        auth: Optional[AuthContext] = Depends(camera_manage_dep),
    ):
        session = live_engine_manager.get_session(camera_id)
        if not session:
            raise HTTPException(404, f"Không tìm thấy phiên phát cho camera {camera_id}")
        _assert_session_access(session, auth, enforce_auth)
        parsed_rule_configs = parse_live_rule_configs_input(req.rule_configs)
        validated_aux = None
        if req.auxiliary_models is not None:
            try:
                validated_aux = parse_auxiliary_models_spec(
                    req.auxiliary_models,
                    models_dir=models_dir,
                    strict=True,
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        try:
            changed_codes = session.update_config(
                target_fps=req.target_fps,
                ai_fps=req.ai_fps,
                roi_polygons=req.roi_polygons,
                enable_no_helmet=req.enable_no_helmet,
                enable_no_vest=req.enable_no_vest,
                enable_restricted_area=req.enable_restricted_area,
                enable_scene_cut=req.enable_scene_cut,
                confirmation_duration_s=req.confirmation_duration_s,
                confirmation_duration_vest_s=req.confirmation_duration_vest_s,
                confirmation_duration_restricted_s=req.confirmation_duration_restricted_s,
                cooldown_s=req.cooldown_s,
                confidence_threshold=req.confidence_threshold,
                rule_configs=parsed_rule_configs,
                auxiliary_models=validated_aux,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "status": "updated",
            "camera_id": camera_id,
            "target_fps": session.target_fps,
            "ai_fps": session.ai_fps,
            "selective_reset_rules": sorted(changed_codes) if isinstance(changed_codes, set) else [],
        }

    if include_snapshot:
        @router.get("/api/live/{camera_id}/snapshot", tags=["Live Stream AI Engine"], summary="Lấy 1 khung hình gốc (JPEG) mới nhất phục vụ vẽ ROI")
        def get_live_snapshot(camera_id: str, auth: Optional[AuthContext] = Depends(camera_read_dep)):
            session = live_engine_manager.get_session(camera_id)
            if not session:
                raise HTTPException(404, f"Không tìm thấy phiên phát cho camera {camera_id}")
            _assert_session_access(session, auth, enforce_auth)
            jpeg = session.get_raw_snapshot_jpeg()
            if not jpeg:
                raise HTTPException(404, f"Chưa có khung hình gốc khả dụng cho camera {camera_id}")
            return Response(
                content=jpeg,
                media_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )

    @router.post("/api/live/{camera_id}/stop", tags=["Live Stream AI Engine"], summary="Dừng phiên phát trực tiếp")
    def stop_live_camera(
        camera_id: str,
        auth: Optional[AuthContext] = Depends(camera_manage_dep),
    ):
        session = live_engine_manager.get_session(camera_id)
        if not session:
            raise HTTPException(404, f"Không tìm thấy phiên phát cho camera {camera_id}")
        _assert_session_access(session, auth, enforce_auth)
        stopped = live_engine_manager.stop_session(camera_id)
        if not stopped:
            raise HTTPException(404, f"Không tìm thấy phiên phát cho camera {camera_id}")
        return {"status": "stopped", "camera_id": camera_id}

    @router.get("/api/live/sessions", tags=["Live Stream AI Engine"], summary="Liệt kê danh sách các camera đang phát trực tiếp")
    def list_live_sessions(
        response: Response,
        auth: Optional[AuthContext] = Depends(camera_read_dep),
    ):
        response.headers["X-Live-Max-Sessions"] = str(live_engine_manager.get_max_sessions())
        should_redact = (
            enforce_auth
            and auth is not None
            and not (auth.is_internal or auth.is_admin)
        )
        sessions = live_engine_manager.list_sessions(redact_model_path=should_redact)
        if (
            enforce_auth
            and auth is not None
            and not (auth.is_internal or auth.is_admin or auth.site_ids is None)
        ):
            filtered = []
            for item in sessions:
                sess = live_engine_manager.get_session(item.get("camera_id", ""))
                if sess is not None and can_access_live_session(sess, auth):
                    filtered.append(item)
                elif sess is None and item.get("managed") and auth.can_access_site(item.get("site_id")):
                    filtered.append(item)
            return filtered
        return sessions

    @router.get("/api/live/evidence/{filename}", tags=["Live Stream AI Engine"], summary="Lấy ảnh bằng chứng vi phạm trực tiếp")
    def get_live_evidence(
        filename: str,
        auth: Optional[AuthContext] = Depends(evidence_read_dep),
    ):
        if not EVIDENCE_FILE_RE.match(filename):
            raise HTTPException(400, "Tên file bằng chứng không hợp lệ")
        ev_root = Path(config.EVIDENCE_DIR).resolve()
        target = (ev_root / filename).resolve()
        if not target.is_relative_to(ev_root):
            raise HTTPException(404, "Không tìm thấy ảnh bằng chứng trực tiếp")

        if (
            enforce_auth
            and auth is not None
            and not (auth.is_internal or auth.is_admin or auth.site_ids is None)
        ):
            owner_info = get_evidence_owner(filename)
            if owner_info is not None:
                ev_site_id, ev_owner_uid, ev_managed = owner_info
                if ev_managed:
                    if not auth.can_access_site(ev_site_id):
                        raise HTTPException(403, "Không có quyền truy cập ảnh bằng chứng thuộc công trường này")
                else:
                    allowed = (ev_owner_uid == auth.user_id) or (
                        bool(ev_site_id) and auth.can_access_site(ev_site_id)
                    )
                    if not allowed:
                        raise HTTPException(403, "Không có quyền truy cập ảnh bằng chứng này")
            else:
                raise HTTPException(
                    403 if target.is_file() else 404,
                    "Không có quyền truy cập ảnh bằng chứng trực tiếp",
                )

        if not target.is_file():
            raise HTTPException(404, "Không tìm thấy ảnh bằng chứng trực tiếp")
        return FileResponse(target, media_type="image/jpeg")

    return router
