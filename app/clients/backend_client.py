"""
Backend HTTP client — lấy cấu hình Safety Rules động và kiểm tra health.
Không gọi Identity Service để kiểm tra quyền (Decentralized Auth).
"""

import logging
import math
import re
import threading
from typing import Any, Optional
import httpx
from app import config
from app.video.video_reader import mask_source
from app.constants import (
    HTTP_REPORTING_INTERNAL_ACTIVE_MODEL,
    HTTP_REPORTING_INTERNAL_TELEMETRY,
    HTTP_SAFETY_RULES_DEFAULT,
    HTTP_SAFETY_RULES_EFFECTIVE,
    HTTP_SAFETY_RULES_INTERNAL_CATALOG,
    HTTP_SAFETY_RULES_INTERNAL_DEFAULT,
    HTTP_SAFETY_RULES_INTERNAL_EFFECTIVE,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_CONFIRMATION_DURATION_S,
    DEFAULT_CONFIRMATION_DURATION_HELMET_S,
    DEFAULT_CONFIRMATION_DURATION_VEST_S,
    DEFAULT_COOLDOWN_DURATION_S,
)
from app.rules.catalog import EffectiveRuleConfig, rule_catalog_registry
from app.observability import build_trace_headers

logger = logging.getLogger(__name__)


def _get_auth_headers() -> dict[str, str]:
    token = getattr(config, "INTERNAL_SERVICE_TOKEN", "")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _get_internal_m2m_headers() -> dict[str, str]:
    headers = _get_auth_headers()
    token = getattr(config, "INTERNAL_SERVICE_TOKEN", "")
    if token:
        headers["x-internal-service-token"] = token
    gw_secret = getattr(config, "GATEWAY_INTERNAL_SECRET", "")
    if gw_secret:
        headers["x-gateway-secret"] = gw_secret
    return build_trace_headers(headers)


class SafetyRulesConfig:
    def __init__(
        self,
        confidence: float,
        confirmation_s: Optional[float] = None,
        cooldown_s: int = DEFAULT_COOLDOWN_DURATION_S,
        enable_no_helmet: bool = True,
        enable_no_vest: bool = True,
        enable_restricted_area: bool = False,
        model_path: Optional[str] = None,
        helmet_confirmation_s: Optional[float] = None,
        vest_confirmation_s: Optional[float] = None,
        restricted_areas: Optional[list[dict[str, Any]]] = None,
        restricted_area_confirmation_s: Optional[float] = None,
        rule_configs: Optional[list[EffectiveRuleConfig]] = None,
        config_version: int = 1,
        zone_id: Optional[str] = None,
        model_version_id: Optional[str] = None,
        model_capabilities: Optional[dict[str, Any]] = None,
    ):
        resolved_helmet = (
            helmet_confirmation_s
            if helmet_confirmation_s is not None
            else (
                confirmation_s
                if confirmation_s is not None
                else DEFAULT_CONFIRMATION_DURATION_HELMET_S
            )
        )
        resolved_vest = (
            vest_confirmation_s
            if vest_confirmation_s is not None
            else DEFAULT_CONFIRMATION_DURATION_VEST_S
        )
        self.confidence = float(confidence)
        self.helmet_confirmation_s = float(resolved_helmet)
        self.confirmation_s = self.helmet_confirmation_s  # Backward-compatible alias
        self.vest_confirmation_s = float(resolved_vest)
        # Thiếu trường (service/payload cũ) -> theo thời gian xác nhận Mũ đã resolve
        self.restricted_area_confirmation_s = float(
            restricted_area_confirmation_s
            if restricted_area_confirmation_s is not None
            else self.helmet_confirmation_s
        )
        self.cooldown_s = int(cooldown_s)
        self.enable_no_helmet = enable_no_helmet
        self.enable_no_vest = enable_no_vest
        self.enable_restricted_area = enable_restricted_area
        self.model_path = model_path
        self.model_version_id = model_version_id
        self.model_capabilities = (
            dict(model_capabilities) if isinstance(model_capabilities, dict) else None
        )
        self.config_version = int(config_version or 1)
        self.zone_id = str(zone_id) if zone_id else None
        self.restricted_areas = [
            area for area in (restricted_areas or []) if isinstance(area, dict)
        ]
        if rule_configs is not None:
            self.rule_configs: list[EffectiveRuleConfig] = list(rule_configs)
        else:
            self.rule_configs = rule_catalog_registry.build_effective_rules_from_legacy(
                enable_no_helmet=enable_no_helmet,
                enable_no_vest=enable_no_vest,
                enable_restricted_area=enable_restricted_area,
                helmet_confirmation_s=self.helmet_confirmation_s,
                vest_confirmation_s=self.vest_confirmation_s,
                restricted_confirmation_s=self.restricted_area_confirmation_s,
                cooldown_s=float(self.cooldown_s),
                confidence_threshold=self.confidence,
            )


_FALLBACK = SafetyRulesConfig(
    confidence=DEFAULT_CONFIDENCE_THRESHOLD,
    helmet_confirmation_s=float(DEFAULT_CONFIRMATION_DURATION_HELMET_S),
    vest_confirmation_s=float(DEFAULT_CONFIRMATION_DURATION_VEST_S),
    cooldown_s=DEFAULT_COOLDOWN_DURATION_S,
)

_SYNC_CLIENT_LOCK = threading.Lock()
_SHARED_SYNC_CLIENT: Optional[httpx.Client] = None
_REAL_HTTPX_CLIENT = httpx.Client


def _get_shared_sync_client() -> httpx.Client:
    """Trả về shared httpx.Client (connection pooling + HTTP keep-alive thread-safe)."""
    global _SHARED_SYNC_CLIENT
    client = _SHARED_SYNC_CLIENT
    if client is not None and not client.is_closed:
        return client
    with _SYNC_CLIENT_LOCK:
        if _SHARED_SYNC_CLIENT is None or _SHARED_SYNC_CLIENT.is_closed:
            _SHARED_SYNC_CLIENT = _REAL_HTTPX_CLIENT(
                timeout=5.0,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        return _SHARED_SYNC_CLIENT


def close_shared_sync_client() -> None:
    """Đóng shared httpx.Client khi server shutdown."""
    global _SHARED_SYNC_CLIENT
    with _SYNC_CLIENT_LOCK:
        if _SHARED_SYNC_CLIENT is not None and not _SHARED_SYNC_CLIENT.is_closed:
            try:
                _SHARED_SYNC_CLIENT.close()
            except Exception:
                pass
        _SHARED_SYNC_CLIENT = None


def _sync_request(method: str, url: str, *, timeout: float, **kwargs) -> httpx.Response:
    if httpx.Client is _REAL_HTTPX_CLIENT:
        client = _get_shared_sync_client()
        return client.request(method.upper(), url, timeout=timeout, **kwargs)
    with httpx.Client(timeout=timeout) as client:
        req_fn = getattr(client, method.lower())
        return req_fn(url, **kwargs)


def _parse_safety_rules_payload(data: dict) -> SafetyRulesConfig:
    raw_rules = data.get("rules")
    rules_dict: dict = raw_rules if isinstance(raw_rules, dict) else {}
    raw_model_version = data.get("modelVersion")
    model_version: dict = raw_model_version if isinstance(raw_model_version, dict) else {}

    raw_model_path = model_version.get("modelPath")
    model_path = (
        str(raw_model_path).strip()
        if isinstance(raw_model_path, str) and raw_model_path.strip()
        else None
    )
    raw_mv_id = (
        model_version.get("id")
        or data.get("modelVersionId")
        or rules_dict.get("modelVersionId")
    )
    model_version_id = str(raw_mv_id).strip() if isinstance(raw_mv_id, str) and raw_mv_id.strip() else None
    raw_caps = model_version.get("capabilities")
    model_capabilities = dict(raw_caps) if isinstance(raw_caps, dict) else None

    raw_helmet = data.get("helmetConfirmationDuration")
    if raw_helmet is None:
        raw_helmet = data.get("confirmationDuration")
    if raw_helmet is None:
        raw_helmet = DEFAULT_CONFIRMATION_DURATION_HELMET_S

    raw_vest = data.get("vestConfirmationDuration")
    if raw_vest is None:
        raw_vest = DEFAULT_CONFIRMATION_DURATION_VEST_S

    raw_restricted_confirm = data.get("restrictedAreaConfirmationDuration")
    if raw_restricted_confirm is None:
        raw_restricted_confirm = raw_helmet

    raw_restricted_areas = data.get("restrictedAreas")
    restricted_areas = (
        [item for item in raw_restricted_areas if isinstance(item, dict)]
        if isinstance(raw_restricted_areas, list)
        else []
    )

    parsed_rule_configs: Optional[list[EffectiveRuleConfig]] = None
    raw_rule_configs = data.get("ruleConfigs")
    if isinstance(raw_rule_configs, list) and len(raw_rule_configs) > 0:
        parsed_list: list[EffectiveRuleConfig] = []
        for item in raw_rule_configs:
            parsed_item = rule_catalog_registry.parse_effective_rule_item(item)
            if parsed_item is not None:
                parsed_list.append(parsed_item)
        if parsed_list:
            parsed_rule_configs = parsed_list

    raw_config_version = data.get("configVersion", 1)
    try:
        config_version = int(raw_config_version)
    except (TypeError, ValueError):
        config_version = 1

    raw_zone_id = data.get("zoneId")
    zone_id = str(raw_zone_id).strip() if isinstance(raw_zone_id, str) and raw_zone_id.strip() else None

    return SafetyRulesConfig(
        confidence=float(data.get("confidenceThreshold", DEFAULT_CONFIDENCE_THRESHOLD)),
        helmet_confirmation_s=float(raw_helmet),
        vest_confirmation_s=float(raw_vest),
        restricted_area_confirmation_s=float(raw_restricted_confirm),
        cooldown_s=int(data.get("cooldownDuration", DEFAULT_COOLDOWN_DURATION_S)),
        enable_no_helmet=bool(data.get("enableNoHelmet", rules_dict.get("enableNoHelmet", True))),
        enable_no_vest=bool(data.get("enableNoVest", rules_dict.get("enableNoVest", True))),
        enable_restricted_area=bool(data.get("enableRestrictedArea", rules_dict.get("enableRestrictedArea", False))),
        model_path=model_path,
        model_version_id=model_version_id,
        model_capabilities=model_capabilities,
        restricted_areas=restricted_areas,
        rule_configs=parsed_rule_configs,
        config_version=config_version,
        zone_id=zone_id,
    )


def fetch_rule_catalog_sync(include_archived: bool = False) -> Optional[list[dict[str, Any]]]:
    """GET {SITE_SERVICE_URL}/api/v1/safety-rules/internal/catalog qua M2M internal token."""
    base_url = getattr(config, "SITE_SERVICE_URL", "http://localhost:8891").rstrip("/")
    url = f"{base_url}{HTTP_SAFETY_RULES_INTERNAL_CATALOG}"
    params = {"includeArchived": "true"} if include_archived else {}
    try:
        resp = _sync_request("GET", url, params=params, headers=_get_internal_m2m_headers(), timeout=3.0)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else payload
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        return None
    except Exception as exc:
        logger.debug("Sync rule catalog fetch skipped: %s", mask_source(str(exc)))
        return None


async def fetch_rule_catalog(include_archived: bool = False) -> Optional[list[dict[str, Any]]]:
    """Async GET {SITE_SERVICE_URL}/api/v1/safety-rules/internal/catalog."""
    base_url = getattr(config, "SITE_SERVICE_URL", "http://localhost:8891").rstrip("/")
    url = f"{base_url}{HTTP_SAFETY_RULES_INTERNAL_CATALOG}"
    params = {"includeArchived": "true"} if include_archived else {}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(url, params=params, headers=_get_internal_m2m_headers())
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("data") if isinstance(payload, dict) else payload
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
            return None
    except Exception as exc:
        logger.debug("Async rule catalog fetch skipped: %s", mask_source(str(exc)))
        return None


async def fetch_system_default_rules() -> SafetyRulesConfig:
    """
    GET {SITE_SERVICE_URL}/api/v1/safety-rules/internal/system-default
    Falls back to DEFAULT_* constants if Site Service is unreachable.
    """
    base_url = getattr(config, "SITE_SERVICE_URL", "http://localhost:8891").rstrip("/")
    url = f"{base_url}{HTTP_SAFETY_RULES_INTERNAL_DEFAULT}"
    headers = _get_internal_m2m_headers()
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json().get("data", {})
            if isinstance(data, dict):
                return _parse_safety_rules_payload(data)
            return _FALLBACK
    except Exception as exc:
        logger.warning("Failed to fetch safety rules from Site Service (%s). Using fallback defaults.", mask_source(str(exc)))
        return _FALLBACK


async def fetch_effective_rules(camera_id: str, site_id: str) -> SafetyRulesConfig:
    """
    GET {SITE_SERVICE_URL}/api/v1/safety-rules/internal/effective?cameraId={cameraId}&siteId={siteId}
    Falls back to system-default if camera-specific config is unavailable.
    """
    base_url = getattr(config, "SITE_SERVICE_URL", "http://localhost:8891").rstrip("/")
    url = f"{base_url}{HTTP_SAFETY_RULES_INTERNAL_EFFECTIVE}"
    params = {}
    if camera_id:
        params["cameraId"] = camera_id
    if site_id:
        params["siteId"] = site_id
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(url, params=params, headers=_get_internal_m2m_headers())
            resp.raise_for_status()
            data = resp.json().get("data", {})
            if isinstance(data, dict):
                return _parse_safety_rules_payload(data)
            return _FALLBACK
    except Exception as exc:
        logger.warning("Effective rules fetch failed (%s). Falling back to system default.", mask_source(str(exc)))
        return await fetch_system_default_rules()


def fetch_effective_rules_sync(
    camera_id: Optional[str] = None,
    site_id: Optional[str] = None,
) -> Optional[SafetyRulesConfig]:
    """
    GET {SITE_SERVICE_URL}/api/v1/safety-rules/internal/effective
    Lấy cấu hình Safety Rules hiệu lực (Camera Override -> Site -> System Default) qua M2M.
    Trả về None nếu Site Service chưa sẵn sàng để caller giữ nguyên cấu hình đang chạy thay vì đè mặc định.
    """
    if not camera_id and not site_id:
        return None
    base_url = getattr(config, "SITE_SERVICE_URL", "http://localhost:8891").rstrip("/")
    url = f"{base_url}{HTTP_SAFETY_RULES_INTERNAL_EFFECTIVE}"
    params: dict[str, str] = {}
    if camera_id:
        params["cameraId"] = str(camera_id)
    if site_id:
        params["siteId"] = str(site_id)
    try:
        resp = _sync_request("GET", url, params=params, headers=_get_internal_m2m_headers(), timeout=2.5)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return None
        return _parse_safety_rules_payload(data)
    except Exception as exc:
        logger.debug("Sync effective safety rules fetch skipped (%s): %s", camera_id or site_id, mask_source(str(exc)))
        return None


def check_internal_camera_exists_sync(
    camera_id: Optional[str] = None,
    code: Optional[str] = None,
) -> Optional[bool]:
    """
    Kiểm tra camera có còn tồn tại trong Camera Service không qua M2M internal lookup.
    Trả về True (200), False (404 - đã bị xóa khỏi DB), hoặc None (lỗi mạng/5xx để tránh dừng nhầm).
    """
    if not camera_id and not code:
        return None
    base_url = getattr(config, "CAMERA_SERVICE_URL", "http://localhost:8892").rstrip("/")
    url = f"{base_url}/api/v1/cameras/internal/lookup"
    params = {"id": str(camera_id)} if camera_id else {"code": str(code).upper()}
    try:
        resp = _sync_request("GET", url, params=params, headers=_get_internal_m2m_headers(), timeout=2.5)
        if resp.status_code == 200:
            return True
        if resp.status_code == 404:
            return False
        return None
    except Exception as exc:
        logger.debug("Camera existence check skipped (%s): %s", code or camera_id, mask_source(str(exc)))
        return None


def fetch_internal_active_streams_sync(status: str = "ONLINE") -> Optional[list[dict]]:
    """
    GET {CAMERA_SERVICE_URL}/api/v1/cameras/internal/active-streams
    Truy xuất danh sách camera ONLINE kèm URL stream gốc & cấu hình ROI từ Camera Service.
    Trả về None nếu Camera Service chưa sẵn sàng hoặc xác thực thất bại.
    """
    base_url = getattr(config, "CAMERA_SERVICE_URL", "http://localhost:8892").rstrip("/")
    url = f"{base_url}/api/v1/cameras/internal/active-streams"
    try:
        resp = _sync_request("GET", url, params={"status": status}, headers=_get_internal_m2m_headers(), timeout=5.0)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.warning("Failed to fetch internal active streams from Camera Service: %s", mask_source(str(exc)))
        return None


def lookup_internal_camera_sync(camera_id: Optional[str] = None, code: Optional[str] = None) -> Optional[dict]:
    """
    GET {CAMERA_SERVICE_URL}/api/v1/cameras/internal/lookup
    Tra cứu thông tin camera nội bộ theo UUID hoặc code (không lộ RTSP password ra FE).
    """
    if not camera_id and not code:
        return None
    base_url = getattr(config, "CAMERA_SERVICE_URL", "http://localhost:8892").rstrip("/")
    url = f"{base_url}/api/v1/cameras/internal/lookup"
    params = {"id": camera_id} if camera_id else {"code": str(code).upper()}
    try:
        resp = _sync_request("GET", url, params=params, headers=_get_internal_m2m_headers(), timeout=4.0)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Failed internal camera lookup (%s): %s", code or camera_id, mask_source(str(exc)))
        return None


def fetch_dynamic_live_max_sessions_sync() -> Optional[int]:
    """
    GET {IDENTITY_SERVICE_URL}/api/v1/system/public
    Đọc cấu hình động `ai.live_max_sessions` từ Identity SystemConfig.
    """
    base_url = getattr(config, "IDENTITY_SERVICE_URL", "http://localhost:9999").rstrip("/")
    url = f"{base_url}/api/v1/system/public"
    headers = {}
    gw_secret = getattr(config, "GATEWAY_INTERNAL_SECRET", "")
    if gw_secret:
        headers["x-gateway-secret"] = gw_secret
    try:
        resp = _sync_request("GET", url, headers=headers, timeout=4.0)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return None
        raw_val = data.get("ai.live_max_sessions")
        if raw_val is None:
            return None
        parsed = int(raw_val)
        return max(1, min(256, parsed))
    except Exception as exc:
        logger.debug("Dynamic ai.live_max_sessions fetch skipped (%s)", exc)
        return None


def fetch_internal_active_model_version_sync(
    model_type: str = "OBJECT_DETECTION",
) -> Optional[dict]:
    """
    GET {REPORTING_SERVICE_URL}/api/v1/ai-models/internal/active-version
    Lấy phiên bản mô hình AI đang được triển khai (DEPLOYED) qua M2M internal token.
    """
    base_url = getattr(config, "REPORTING_SERVICE_URL", "http://localhost:8894").rstrip("/")
    url = f"{base_url}{HTTP_REPORTING_INTERNAL_ACTIVE_MODEL}"
    params = {"modelType": model_type} if model_type else {}
    try:
        resp = _sync_request("GET", url, params=params, headers=_get_internal_m2m_headers(), timeout=3.0)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.debug("Active model version fetch skipped (%s)", exc)
        return None


def push_ai_performance_telemetry_sync(payload: dict[str, Any]) -> bool:
    """
    POST {REPORTING_SERVICE_URL}/api/v1/statistics/internal/record-ai-performance
    Đẩy telemetry hiệu năng AI (fps, latencyMs, p95LatencyMs, e2eAlertLatencyMs, frameCount) sang Reporting Service.
    """
    if not isinstance(payload, dict):
        return False

    camera_id = str(payload.get("cameraId") or "").strip()
    if not camera_id:
        return False

    try:
        fps = float(payload.get("fps", 0.0))
        latency_ms = float(payload.get("latencyMs", 0.0))
        frame_count = int(payload.get("frameCount", 0))
    except (TypeError, ValueError):
        return False

    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(latency_ms) or latency_ms <= 0 or frame_count < 1:
        return False

    clean_payload: dict[str, Any] = {
        "cameraId": camera_id,
        "fps": round(fps, 2),
        "latencyMs": round(latency_ms, 2),
        "frameCount": frame_count,
    }

    for optional_key in ("modelVersionId", "statDate"):
        raw_val = payload.get(optional_key)
        if isinstance(raw_val, str) and raw_val.strip():
            clean_payload[optional_key] = raw_val.strip()

    for numeric_key in ("p95LatencyMs", "e2eAlertLatencyMs"):
        raw_num = payload.get(numeric_key)
        if raw_num is not None:
            try:
                num_val = float(raw_num)
                if math.isfinite(num_val) and num_val >= 0:
                    clean_payload[numeric_key] = round(num_val, 2)
            except (TypeError, ValueError):
                pass

    raw_e2e_count = payload.get("e2eAlertCount")
    if raw_e2e_count is not None:
        try:
            e2e_count_val = int(raw_e2e_count)
            if e2e_count_val > 0:
                clean_payload["e2eAlertCount"] = e2e_count_val
        except (TypeError, ValueError):
            pass

    base_url = getattr(config, "REPORTING_SERVICE_URL", "http://localhost:8894").rstrip("/")
    url = f"{base_url}{HTTP_REPORTING_INTERNAL_TELEMETRY}"
    try:
        resp = _sync_request("POST", url, json=clean_payload, headers=_get_internal_m2m_headers(), timeout=3.0)
        if 200 <= resp.status_code < 300:
            return True
        logger.warning(
            "Reporting telemetry push rejected (HTTP %d) for camera %s",
            resp.status_code,
            camera_id,
        )
        return False
    except Exception as exc:
        logger.debug("Reporting telemetry push skipped for camera %s (%s)", camera_id, mask_source(str(exc)))
        return False


_CAMERA_MEDIA_URI_RE = re.compile(
    r"^media://(?:camera-videos/)?([0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})/?$",
    re.IGNORECASE,
)


def parse_camera_media_file_id(raw_url: Optional[str]) -> Optional[str]:
    """Trích xuất UUID fileId từ URI media://<fileId> hoặc media://camera-videos/<fileId>."""
    if not isinstance(raw_url, str):
        return None
    match = _CAMERA_MEDIA_URI_RE.match(raw_url.strip())
    return match.group(1) if match else None


def resolve_media_video_presign_info_sync(
    file_id: str,
    site_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """
    GET {MEDIA_SERVICE_URL}/api/v1/files/internal/camera-videos/{file_id}/presign
    Trả về payload { fileId, siteId, presignedUrl, expiresIn } cho video camera riêng tư.
    """
    cleaned_id = str(file_id or "").strip()
    if not cleaned_id:
        return None
    base_url = getattr(config, "MEDIA_SERVICE_URL", "http://localhost:8890").rstrip("/")
    url = f"{base_url}/api/v1/files/internal/camera-videos/{cleaned_id}/presign"
    params = {"siteId": str(site_id)} if site_id else {}
    try:
        resp = _sync_request("GET", url, params=params, headers=_get_internal_m2m_headers(), timeout=4.0)
        resp.raise_for_status()
        payload = resp.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(data, dict) and pick_media_video_stream_url(data):
            return data
        return None
    except Exception as exc:
        logger.warning(
            "Failed resolving private camera-video presigned URL (%s): %s",
            cleaned_id,
            mask_source(str(exc)),
        )
        return None


def resolve_media_video_presigned_url_sync(
    file_id: str,
    site_id: Optional[str] = None,
) -> Optional[str]:
    """Lấy URL ký ngắn hạn (900s) để AI đọc video camera riêng tư, ưu tiên endpoint nội bộ."""
    info = resolve_media_video_presign_info_sync(file_id=file_id, site_id=site_id)
    if isinstance(info, dict):
        return pick_media_video_stream_url(info)
    return None


def pick_media_video_stream_url(info: dict[str, Any]) -> Optional[str]:
    """
    Chọn URL cho AI đọc video: ưu tiên internalUrl (vd http://ppe-minio:9000, mạng Docker),
    fallback presignedUrl (public endpoint cho trình duyệt, vd http://localhost:9000 khi chạy local
    sẽ bị chặn chống SSRF bên trong container).
    """
    for key in ("internalUrl", "presignedUrl"):
        candidate = info.get(key)
        if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
            return candidate
    return None
