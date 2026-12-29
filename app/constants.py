"""
Centralized constants for smart-ppe-ai-service.
NEVER hard-code these values elsewhere in the codebase.
"""

import os

# ─── Kafka ───────────────────────────────────────────────────────────────────
KAFKA_TOPIC_VIOLATION = "ppe.violation.detected"
KAFKA_TOPIC_CATALOG_UPDATED = "ppe.catalog.updated"
KAFKA_TOPIC_RULES_UPDATED = "ppe.rules.updated"
KAFKA_TOPIC_AI_MODEL_DEPLOYED = "ppe.ai_model.deployed"
KAFKA_PRODUCER_ID = "ai-inference-engine"

# ─── Redis Pub/Sub Channels (Hot-Reload) ─────────────────────────────────────
REDIS_CHANNEL_CATALOG_UPDATED = "ppe.catalog.updated"
REDIS_CHANNEL_RULES_UPDATED = "ppe.rules.updated"
REDIS_CHANNEL_AI_MODEL_DEPLOYED = "ppe.ai_model.deployed"

# ─── HTTP Integration Endpoints ───────────────────────────────────────────────
HTTP_EVENTS_ENDPOINT = "/api/v1/integration/ai-vision/events"
HTTP_BATCH_ENDPOINT = "/api/v1/integration/ai-vision/events/batch"
HTTP_SAFETY_RULES_DEFAULT = "/api/v1/safety-rules/system-default"
HTTP_SAFETY_RULES_EFFECTIVE = "/api/v1/safety-rules/effective"
HTTP_SAFETY_RULES_INTERNAL_DEFAULT = "/api/v1/safety-rules/internal/system-default"
HTTP_SAFETY_RULES_INTERNAL_EFFECTIVE = "/api/v1/safety-rules/internal/effective"
HTTP_SAFETY_RULES_INTERNAL_CATALOG = "/api/v1/safety-rules/internal/catalog"
HTTP_REPORTING_INTERNAL_TELEMETRY = "/api/v1/statistics/internal/record-ai-performance"
HTTP_REPORTING_INTERNAL_ACTIVE_MODEL = "/api/v1/ai-models/internal/active-version"

# ─── Internal Events ─────────────────────────────────────────────────────────
EVENT_AI_MODEL_DEPLOYED = "ppe.ai_model.deployed"

# ─── Telemetry Limits & Defaults ─────────────────────────────────────────────
DEFAULT_TELEMETRY_PUSH_INTERVAL_S: float = 30.0
TELEMETRY_MAX_FPS: float = 240.0
TELEMETRY_MAX_LATENCY_MS: float = 10000.0
TELEMETRY_MAX_P95_LATENCY_MS: float = 60000.0
TELEMETRY_MAX_E2E_ALERT_LATENCY_MS: float = 60000.0
TELEMETRY_MAX_FRAME_COUNT: int = 1_000_000

# ─── MinIO / Object Storage ───────────────────────────────────────────────────
MINIO_BUCKET = "ppe-evidences"
MINIO_EVIDENCE_PREFIX = "evidences"

# ─── Detection Labels (normalized) ───────────────────────────────────────────
LABEL_PERSON = "PERSON"
LABEL_HARD_HAT = "HARD_HAT"
LABEL_HELMET = "HELMET"
LABEL_SAFETY_VEST = "SAFETY_VEST"

# ─── Violation Types ──────────────────────────────────────────────────────────
VIOLATION_NO_HELMET = "NO_HELMET"
VIOLATION_NO_VEST = "NO_VEST"
VIOLATION_RESTRICTED_AREA = "RESTRICTED_AREA"
VIOLATION_NO_GLOVES = "NO_GLOVES"
VIOLATION_NO_GOGGLES = "NO_GOGGLES"
VIOLATION_NO_BOOTS = "NO_BOOTS"
VIOLATION_NO_HARNESS = "NO_HARNESS"
VIOLATION_PEOPLE_COUNT_LIMIT = "PEOPLE_COUNT_LIMIT"
VIOLATION_FIRE_SMOKE = "FIRE_SMOKE"
VIOLATION_FALL_DETECTED = "FALL_DETECTED"

# ─── Rule Categories & AI Strategy Types (Phase 2/3 Dynamic Catalog) ─────────
RULE_CATEGORY_PPE = "PPE"
RULE_CATEGORY_ZONE = "ZONE"
RULE_CATEGORY_HAZARD = "HAZARD"
RULE_CATEGORY_BEHAVIOR = "BEHAVIOR"

STRATEGY_PPE_BODY_REGION = "PPE_BODY_REGION"
STRATEGY_POLYGON_ROI = "POLYGON_ROI"
STRATEGY_STANDALONE_EVENT = "STANDALONE_EVENT"
STRATEGY_POSE_BEHAVIOR = "POSE_BEHAVIOR"

PRESENCE_MODE_ABSENCE = "ABSENCE"
PRESENCE_MODE_PRESENCE = "PRESENCE"

# ─── Severity Levels ──────────────────────────────────────────────────────────
SEVERITY_CRITICAL = "CRITICAL"
SEVERITY_HIGH = "HIGH"
SEVERITY_MEDIUM = "MEDIUM"
SEVERITY_LOW = "LOW"

# ─── Safety Rule Defaults (fallback if API unreachable) ──────────────────────
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.8
DEFAULT_CONFIRMATION_DURATION_S: int = 2       # seconds
DEFAULT_CONFIRMATION_DURATION_HELMET_S: float = 2.0  # seconds
DEFAULT_CONFIRMATION_DURATION_VEST_S: float = 4.0    # seconds (allows transient profile turns/occlusion)
# Default cho cấu hình site mới. KHÔNG dùng làm fallback runtime khi payload thiếu trường:
# khi thiếu restrictedAreaConfirmationDuration, thời gian xác nhận Vùng cấm = thời gian xác nhận Mũ đang hiệu lực.
DEFAULT_CONFIRMATION_DURATION_RESTRICTED_S: float = 2.0  # seconds
DEFAULT_PROFILE_ASPECT_RATIO_MIN: float = 0.24       # below this W/H ratio, person is in profile view
DEFAULT_COMPLIANT_GRACE_PERIOD_S: float = 1.0        # grace period before starting candidate streak
DEFAULT_COOLDOWN_DURATION_S: int = 30           # seconds

# ─── Violation States ─────────────────────────────────────────────────────────
STATE_COMPLIANT = "COMPLIANT"
STATE_CANDIDATE = "VIOLATION_CANDIDATE"
STATE_CONFIRMED = "CONFIRMED_VIOLATION"
STATE_UNKNOWN = "UNKNOWN"

# ─── Offline Buffer ───────────────────────────────────────────────────────────
OFFLINE_BUFFER_DB = os.getenv("OFFLINE_BUFFER_DB", "offline_buffer.db")
OFFLINE_BUFFER_BATCH_SIZE = 50

# ─── Frame Defaults ───────────────────────────────────────────────────────────
DEFAULT_FRAME_WIDTH = 1920
DEFAULT_FRAME_HEIGHT = 1080

# ─── Phase 4: Shared Model Registry, Inference Queue & Worker Sharding ───────
SHARDING_MODE_AUTO = "auto"
SHARDING_MODE_STATIC = "static"
SHARDING_MODE_REDIS = "redis"
SHARDING_MODE_NONE = "none"

REDIS_CLUSTER_WORKERS_ZSET = "ppe:ai:workers:active"
REDIS_CLUSTER_WORKER_KEY_PREFIX = "ppe:ai:workers:"
REDIS_CLUSTER_LEASE_KEY_PREFIX = "ppe:ai:camera_lease:"

DEFAULT_AI_MODEL_CACHE_MAX_MODELS = 8
DEFAULT_AI_INFER_QUEUE_MAX_SIZE = 64
DEFAULT_AI_INFER_WAIT_TIMEOUT_S = 5.0
DEFAULT_AI_CLUSTER_HEARTBEAT_TTL_S = 15.0
DEFAULT_AI_CLUSTER_HEARTBEAT_INTERVAL_S = 5.0

# ─── Contract Version ─────────────────────────────────────────────────────────
CONTRACT_VERSION = "2.1.0-PPE-STABLE"
SCHEMA_VERSION = "3.0"
