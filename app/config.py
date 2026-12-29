"""
Environment configuration — reads from .env / environment variables.
Never log or expose secret values.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from app.constants import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_CONFIRMATION_DURATION_S,
    DEFAULT_CONFIRMATION_DURATION_HELMET_S,
    DEFAULT_CONFIRMATION_DURATION_VEST_S,
    DEFAULT_PROFILE_ASPECT_RATIO_MIN,
    DEFAULT_COMPLIANT_GRACE_PERIOD_S,
    DEFAULT_COOLDOWN_DURATION_S,
    DEFAULT_TELEMETRY_PUSH_INTERVAL_S,
    DEFAULT_AI_CLUSTER_HEARTBEAT_INTERVAL_S,
    DEFAULT_AI_CLUSTER_HEARTBEAT_TTL_S,
    DEFAULT_AI_INFER_QUEUE_MAX_SIZE,
    DEFAULT_AI_INFER_WAIT_TIMEOUT_S,
    DEFAULT_AI_MODEL_CACHE_MAX_MODELS,
    MINIO_BUCKET,
    SHARDING_MODE_AUTO,
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
)

load_dotenv()

# ─── Backend API ──────────────────────────────────────────────────────────────
BACKEND_BASE_URL: str = os.getenv("BACKEND_BASE_URL", os.getenv("INCIDENT_SERVICE_URL", "http://localhost:8893"))
CAMERA_SERVICE_URL: str = os.getenv("CAMERA_SERVICE_URL", "http://localhost:8892")
SITE_SERVICE_URL: str = os.getenv("SITE_SERVICE_URL", "http://localhost:8891")
REPORTING_SERVICE_URL: str = os.getenv("REPORTING_SERVICE_URL", "http://localhost:8894")
IDENTITY_SERVICE_URL: str = os.getenv("IDENTITY_SERVICE_URL", "http://localhost:9999")
_DEFAULT_MEDIA_URL: str = (
    "http://media-service:8890"
    if os.path.exists("/.dockerenv")
    else "http://localhost:8890"
)
MEDIA_SERVICE_URL: str = os.getenv("MEDIA_SERVICE_URL", _DEFAULT_MEDIA_URL)
GATEWAY_INTERNAL_SECRET: str = os.getenv("GATEWAY_INTERNAL_SECRET", "")
INTERNAL_SERVICE_TOKEN: str = os.getenv("INTERNAL_SERVICE_TOKEN", os.getenv("AI_SERVICE_TOKEN", ""))

# ─── Kafka ────────────────────────────────────────────────────────────────────
KAFKA_BROKER: str = os.getenv("KAFKA_BROKER", "localhost:9092")
KAFKA_ENABLED: bool = os.getenv("KAFKA_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def _normalize_minio_endpoint(raw: str) -> tuple[str, bool]:
    val = (raw or "localhost:9000").strip().rstrip("/")
    if val.startswith("https://"):
        return val[len("https://"):], True
    if val.startswith("http://"):
        return val[len("http://"):], False
    return val, False


_MINIO_ENDPOINT_HOST, _MINIO_URL_SECURE = _normalize_minio_endpoint(
    os.getenv("MINIO_ENDPOINT", os.getenv("PPE_MINIO_ENDPOINT", "localhost:9000"))
)

# ─── MinIO ────────────────────────────────────────────────────────────────────
MINIO_ENDPOINT: str = _MINIO_ENDPOINT_HOST
MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", os.getenv("PPE_MINIO_ROOT_USER", "minio_admin"))
MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", os.getenv("PPE_MINIO_ROOT_PASSWORD", ""))   # NEVER log this
MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "true" if _MINIO_URL_SECURE else "false").lower() == "true"
MINIO_BUCKET_NAME: str = os.getenv("MINIO_BUCKET", os.getenv("PPE_MINIO_BUCKET_EVIDENCES", MINIO_BUCKET))

# ─── Safety Rule Fallbacks ────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD: float = float(
    os.getenv("CONFIDENCE_THRESHOLD", str(DEFAULT_CONFIDENCE_THRESHOLD))
)
CONFIRMATION_DURATION_S: int = int(
    os.getenv("CONFIRMATION_DURATION_S", str(DEFAULT_CONFIRMATION_DURATION_S))
)
CONFIRMATION_DURATION_HELMET_S: float = max(
    0.5, float(os.getenv("CONFIRMATION_DURATION_HELMET_S", str(DEFAULT_CONFIRMATION_DURATION_HELMET_S)))
)
CONFIRMATION_DURATION_VEST_S: float = max(
    0.5, float(os.getenv("CONFIRMATION_DURATION_VEST_S", str(DEFAULT_CONFIRMATION_DURATION_VEST_S)))
)
CONFIRMATION_DURATION_MAP: dict = {
    VIOLATION_NO_HELMET: CONFIRMATION_DURATION_HELMET_S,
    VIOLATION_NO_VEST: CONFIRMATION_DURATION_VEST_S,
}
COOLDOWN_DURATION_S: int = int(
    os.getenv("COOLDOWN_DURATION_S", str(DEFAULT_COOLDOWN_DURATION_S))
)

# ─── Model ────────────────────────────────────────────────────────────────────
YOLO_MODEL_PATH: str = os.getenv("YOLO_MODEL_PATH", "models/yolo11s_joint_phase3.pt")
MODEL_PATH: str = os.getenv("MODEL_PATH", YOLO_MODEL_PATH)
MODELS_DIR: str = os.getenv(
    "MODELS_DIR",
    str((Path(__file__).resolve().parent.parent / "models").resolve()),
)
MODEL_IMGSZ: int = int(os.getenv("MODEL_IMGSZ", "640"))
DEVICE: str = os.getenv("DEVICE", "")           # empty = auto (mps if available, else cpu)

# ─── Video source ─────────────────────────────────────────────────────────────
DEFAULT_SOURCE: str = os.getenv("VIDEO_SOURCE", "")
FALLBACK_FPS: float = 25.0
EMPTY_FRAME_TOLERANCE: int = 30

# ─── Camera & Site identity ───────────────────────────────────────────────────
DEFAULT_CAMERA_ID: str = os.getenv("CAMERA_ID", "CAM-01")
SITE_CODE: str = os.getenv("SITE_CODE", "SITE-01")
SAVE_OUTPUT_VIDEO: bool = os.getenv("SAVE_OUTPUT_VIDEO", "true").lower() == "true"

# ─── PPE–Person Association (VI-04) ──────────────────────────────────────────
PPE_HEAD_X_MARGIN: float = 0.15
PPE_HEAD_Y_MAX: float = 0.40
PPE_TORSO_Y_MIN: float = 0.25
PPE_TORSO_Y_MAX: float = 0.85
PPE_TORSO_IOU_MIN: float = 0.10

# ─── Safety Rules filters (VI-05) ────────────────────────────────────────────
REQUIRED_PPE: tuple = ("helmet", "safety_vest")
PERSON_CONFIDENCE_THRESHOLD: float = 0.5
PERSON_EDGE_MARGIN_PX: int = 2
PERSON_MIN_VISIBLE_WIDTH_PX: int = 150
MIN_PERSON_HEIGHT_PX: int = 60
PERSON_PROFILE_ASPECT_RATIO_MIN: float = float(
    os.getenv("PERSON_PROFILE_ASPECT_RATIO_MIN", str(DEFAULT_PROFILE_ASPECT_RATIO_MIN))
)
COMPLIANT_GRACE_PERIOD_S: float = float(
    os.getenv("COMPLIANT_GRACE_PERIOD_S", str(DEFAULT_COMPLIANT_GRACE_PERIOD_S))
)

# ─── Track ID-switch handling (VI-07) ────────────────────────────────────────
ID_SWITCH_GRACE_S: float = 2.0
ID_SWITCH_MAX_DIST_RATIO: float = 0.5

# ─── Local evidence directory (offline fallback) ──────────────────────────────
EVIDENCE_DIR: str = os.getenv("EVIDENCE_DIR", "evidences")

# ─── Auth / RS256 JWKS (decentralized verification) ──────────────────────────
JWT_PUBLIC_KEY: str = os.getenv("JWT_PUBLIC_KEY", "").replace("\\n", "\n")
JWT_PUBLIC_KEY_PATH: str = os.getenv("JWT_PUBLIC_KEY_PATH", "keys/public.key.pem")
AUTH_JWKS_URL: str = os.getenv(
    "AUTH_JWKS_URL",
    f"{IDENTITY_SERVICE_URL.rstrip('/')}/.well-known/jwks.json",
)
JWT_JWKS_CACHE_TTL_S: int = max(30, int(os.getenv("JWT_JWKS_CACHE_TTL_S", "300")))

# ─── Redis (Token Revocation Sync) ───────────────────────────────────────────
REDIS_URL: str = os.getenv("REDIS_URL", "").strip()
REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost").strip() or "localhost"
REDIS_PORT: int = max(1, int(os.getenv("REDIS_PORT", "6379")))
REDIS_PASSWORD: str = os.getenv("REDIS_PASSWORD", "")
REDIS_ENABLED: bool = os.getenv("REDIS_ENABLED", "false").strip().lower() in ("1", "true", "yes")

# ─── 24/7 Live Camera Sync & Dynamic Limits ─────────────────────────────────
LIVE_MAX_SESSIONS_DEFAULT: int = max(1, int(os.getenv("LIVE_MAX_SESSIONS", "16")))
AI_AUTO_SYNC_ENABLED: bool = os.getenv("AI_AUTO_SYNC_ENABLED", "true").strip().lower() in ("1", "true", "yes")
AI_CAMERA_SYNC_INTERVAL_S: float = max(5.0, float(os.getenv("AI_CAMERA_SYNC_INTERVAL_S", "15")))
AI_MODEL_POLL_INTERVAL_S: float = max(5.0, float(os.getenv("AI_MODEL_POLL_INTERVAL_S", "60")))
AI_CATALOG_POLL_INTERVAL_S: float = max(15.0, float(os.getenv("AI_CATALOG_POLL_INTERVAL_S", "300")))
AI_HOT_RELOAD_REDIS_ENABLED: bool = os.getenv(
    "AI_HOT_RELOAD_REDIS_ENABLED",
    "true" if REDIS_ENABLED else "false",
).strip().lower() in ("1", "true", "yes")
AI_HOT_RELOAD_KAFKA_ENABLED: bool = os.getenv(
    "AI_HOT_RELOAD_KAFKA_ENABLED",
    "false",
).strip().lower() in ("1", "true", "yes")
AI_HOT_RELOAD_KAFKA_GROUP_ID: str = (
    os.getenv("AI_HOT_RELOAD_KAFKA_GROUP_ID", "ppe-ai-hot-reload-group").strip()
    or "ppe-ai-hot-reload-group"
)
AI_TELEMETRY_ENABLED: bool = os.getenv("AI_TELEMETRY_ENABLED", "true").strip().lower() in ("1", "true", "yes")
AI_TELEMETRY_PUSH_INTERVAL_S: float = max(
    5.0,
    float(os.getenv("AI_TELEMETRY_PUSH_INTERVAL_S", str(DEFAULT_TELEMETRY_PUSH_INTERVAL_S))),
)
LIVE_DISPATCH_DEFAULT: bool = (os.getenv("LIVE_DISPATCH_ENABLED") or "true").strip().lower() in ("1", "true", "yes")
LIVE_ALLOW_HTTP_STREAMS: bool = os.getenv("LIVE_ALLOW_HTTP_STREAMS", "false").strip().lower() in ("1", "true", "yes")
LIVE_UPLOAD_MAX_MB: int = max(1, int(os.getenv("LIVE_UPLOAD_MAX_MB", "200")))
LIVE_UPLOAD_MAX_FILES: int = max(1, int(os.getenv("LIVE_UPLOAD_MAX_FILES", "20")))
LIVE_UPLOAD_MAX_AGE_HOURS: float = max(0.0, float(os.getenv("LIVE_UPLOAD_MAX_AGE_HOURS", "72")))
LIVE_ALLOWED_RTSP_HOSTS: set[str] = {
    h.strip().lower() for h in os.getenv("LIVE_ALLOWED_RTSP_HOSTS", "").split(",") if h.strip()
}
LIVE_ALLOWED_RTSP_CIDRS: list[str] = [
    c.strip() for c in os.getenv("LIVE_ALLOWED_RTSP_CIDRS", "").split(",") if c.strip()
]
LIVE_MAX_VIEWERS_PER_CAMERA: int = max(1, int(os.getenv("LIVE_MAX_VIEWERS_PER_CAMERA", "8")))
LIVE_STALE_SESSION_TTL_S: float = max(10.0, float(os.getenv("LIVE_STALE_SESSION_TTL_S", "300")))
LIVE_MAX_LOCAL_EVIDENCES: int = max(50, int(os.getenv("LIVE_MAX_LOCAL_EVIDENCES", "500")))
AI_ALLOWED_HOSTS: list[str] = [
    h.strip()
    for h in os.getenv("AI_ALLOWED_HOSTS", "127.0.0.1,localhost,ai-service").split(",")
    if h.strip()
]

# ─── Phase 4: Shared VRAM Registry, Multi-Model & Camera Worker Sharding ─────
AI_MODEL_CACHE_MAX_MODELS: int = max(
    1,
    int(os.getenv("AI_MODEL_CACHE_MAX_MODELS", str(DEFAULT_AI_MODEL_CACHE_MAX_MODELS))),
)
AI_INFER_QUEUE_MAX_SIZE: int = max(
    1,
    int(os.getenv("AI_INFER_QUEUE_MAX_SIZE", str(DEFAULT_AI_INFER_QUEUE_MAX_SIZE))),
)
AI_INFER_WAIT_TIMEOUT_S: float = max(
    0.1,
    float(os.getenv("AI_INFER_WAIT_TIMEOUT_S", str(DEFAULT_AI_INFER_WAIT_TIMEOUT_S))),
)
AI_AUXILIARY_MODELS: str = os.getenv("AI_AUXILIARY_MODELS", "").strip()

AI_SHARDING_MODE: str = (
    os.getenv("AI_SHARDING_MODE", SHARDING_MODE_AUTO).strip().lower() or SHARDING_MODE_AUTO
)
AI_WORKER_ID: str = os.getenv("AI_WORKER_ID", "").strip()
AI_WORKER_TOTAL: int = max(1, int(os.getenv("AI_WORKER_TOTAL", "1")))
AI_CLUSTER_STATIC_WORKERS: list[str] = [
    w.strip()
    for w in os.getenv("AI_CLUSTER_STATIC_WORKERS", "").split(",")
    if w.strip()
]
AI_CLUSTER_HEARTBEAT_TTL_S: float = max(
    3.0,
    float(os.getenv("AI_CLUSTER_HEARTBEAT_TTL_S", str(DEFAULT_AI_CLUSTER_HEARTBEAT_TTL_S))),
)
AI_CLUSTER_HEARTBEAT_INTERVAL_S: float = max(
    1.0,
    float(os.getenv("AI_CLUSTER_HEARTBEAT_INTERVAL_S", str(DEFAULT_AI_CLUSTER_HEARTBEAT_INTERVAL_S))),
)
AI_CLUSTER_LEASE_ENABLED: bool = os.getenv("AI_CLUSTER_LEASE_ENABLED", "true").strip().lower() in (
    "1",
    "true",
    "yes",
)


def resolve_source(source: str):
    """Normalize video source: numeric string → webcam index, else keep as-is."""
    if source is None:
        return None
    s = str(source).strip()
    if s.isdigit():
        return int(s)
    return s
