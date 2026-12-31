"""
Observability utilities for smart-ppe-ai-service:
- Correlation Trace ID via contextvars (x-trace-id / x-request-id)
- Structured single-line JSON log formatter with secret/RTSP redaction
- Isolated Prometheus CollectorRegistry metrics (HTTP RED + AI pipeline)
"""

from __future__ import annotations

import contextvars
from datetime import datetime, timezone
import hmac
import json
import logging
import os
import re
import time
from typing import Optional
import uuid

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

SAFE_TRACE_ID_REGEX = re.compile(r"^[a-zA-Z0-9._:-]{1,128}$")
_RTSP_CRED_REGEX = re.compile(r"(rtsps?://)([^/@\s:]+):([^/@\s]+)@", re.IGNORECASE)
_QUERY_SECRET_REGEX = re.compile(
    r"([?&](?:token|ticket|access_token|api_key|secret|password)=)[^&#\s]*",
    re.IGNORECASE,
)

_trace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="")


def generate_trace_id() -> str:
    """Generate a time-ordered UUIDv7-compatible hex ID matching SAFE_TRACE_ID_REGEX."""
    ts_ms = int(time.time() * 1000) & ((1 << 48) - 1)
    rand_a = int.from_bytes(os.urandom(2), "big") & 0x0FFF
    rand_b = int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)
    val = (ts_ms << 80) | (0x7 << 76) | (rand_a << 64) | (0x2 << 62) | rand_b
    return str(uuid.UUID(int=val))


def is_valid_trace_id(val: Optional[str]) -> bool:
    return bool(val and isinstance(val, str) and SAFE_TRACE_ID_REGEX.match(val))


def get_trace_id() -> str:
    return _trace_id_var.get()


def set_trace_id(trace_id: str) -> contextvars.Token[str]:
    clean = trace_id if is_valid_trace_id(trace_id) else generate_trace_id()
    return _trace_id_var.set(clean)


def reset_trace_id(token: contextvars.Token[str]) -> None:
    _trace_id_var.reset(token)


def get_or_create_trace_id(explicit: Optional[str] = None) -> str:
    if is_valid_trace_id(explicit):
        return str(explicit)
    current = get_trace_id()
    if is_valid_trace_id(current):
        return current
    return generate_trace_id()


def build_trace_headers(
    base: Optional[dict[str, str]] = None,
    trace_id: Optional[str] = None,
) -> dict[str, str]:
    headers = dict(base) if base else {}
    tid = trace_id if is_valid_trace_id(trace_id) else get_trace_id()
    if is_valid_trace_id(tid):
        headers["x-trace-id"] = str(tid)
        headers["x-request-id"] = str(tid)
    return headers


def redact_sensitive_text(text: str) -> str:
    if not text:
        return text
    out = _RTSP_CRED_REGEX.sub(r"\1[REDACTED]:[REDACTED]@", text)
    out = _QUERY_SECRET_REGEX.sub(r"\1[REDACTED]", out)
    return out


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON log formatter enriched with traceId and secret redaction."""

    def __init__(self, service_name: str = "ai-service") -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        raw_message = record.getMessage()
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "service": self.service_name,
            "logger": record.name,
            "message": redact_sensitive_text(raw_message),
        }
        tid = get_trace_id()
        if tid:
            payload["traceId"] = tid
            payload["requestId"] = tid
        if record.exc_info:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_structured_logging(service_name: str = "ai-service") -> None:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter(service_name=service_name))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


# Isolated Prometheus registry so pytest reloads never trigger duplicate collector errors
METRICS_REGISTRY = CollectorRegistry()

ai_http_requests_total = Counter(
    "ai_http_requests_total",
    "Total HTTP requests handled by smart-ppe-ai-service",
    ["method", "route", "status_code"],
    registry=METRICS_REGISTRY,
)

ai_http_request_duration_seconds = Histogram(
    "ai_http_request_duration_seconds",
    "HTTP request duration in seconds for smart-ppe-ai-service",
    ["method", "route", "status_code"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=METRICS_REGISTRY,
)

ai_active_camera_sessions = Gauge(
    "ai_active_camera_sessions",
    "Number of currently active camera inference sessions",
    registry=METRICS_REGISTRY,
)

ai_inference_duration_seconds = Histogram(
    "ai_inference_duration_seconds",
    "AI model inference duration per frame in seconds",
    ["model_role"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=METRICS_REGISTRY,
)

ai_violations_emitted_total = Counter(
    "ai_violations_emitted_total",
    "Total violation events emitted by smart-ppe-ai-service",
    ["transport", "status"],
    registry=METRICS_REGISTRY,
)


def verify_metrics_token(auth_header: Optional[str], token_header: Optional[str]) -> bool:
    required = os.getenv("METRICS_TOKEN", "").strip()
    if not required:
        return True
    provided = ""
    if auth_header and auth_header.startswith("Bearer "):
        provided = auth_header[7:].strip()
    elif token_header:
        provided = token_header.strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), required.encode("utf-8"))


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(METRICS_REGISTRY), CONTENT_TYPE_LATEST
