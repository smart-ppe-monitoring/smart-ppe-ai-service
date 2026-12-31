"""Tests for Trace ID propagation, structured JSON logging, and Prometheus /metrics."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.events import http_publisher, kafka_publisher
from app.observability import (
    JsonLogFormatter,
    build_trace_headers,
    generate_trace_id,
    get_trace_id,
    is_valid_trace_id,
    redact_sensitive_text,
    reset_trace_id,
    set_trace_id,
)
from app.schemas.violation_event import (
    Detection,
    EventMetadata,
    EventSummary,
    Evidence,
    ViolationEvent,
    ViolationItem,
)
from app.server import app


def _sample_event() -> ViolationEvent:
    return ViolationEvent(
        cameraCode="CAM-OBS-01",
        timestamp="2026-12-31T08:00:00.000Z",
        evidence=Evidence(snapshotUrl="http://minio:9000/ppe-evidences/snap.jpg"),
        detections=[
            Detection(
                **{
                    "class": "PERSON",
                    "confidence": 0.95,
                    "box": {"x": 10, "y": 20, "width": 100, "height": 200},
                }
            )
        ],
        violations=[
            ViolationItem(
                violationType="NO_HELMET",
                severity="HIGH",
                description="Missing helmet",
                confidence=0.92,
            )
        ],
        summary=EventSummary(totalPersons=1, totalViolations=1, highestSeverity="HIGH"),
        metadata=EventMetadata(confirmedDurationMs=2000, cooldownDurationMs=30000),
    )


def test_trace_id_helpers_and_json_log_redaction() -> None:
    tid = generate_trace_id()
    assert is_valid_trace_id(tid)
    assert not is_valid_trace_id("bad\r\ninjection")
    assert "rtsp://[REDACTED]:[REDACTED]@10.0.0.1/stream" in redact_sensitive_text(
        "rtsp://admin:superpass@10.0.0.1/stream"
    )
    assert "token=[REDACTED]" in redact_sensitive_text("https://example.com?token=secret123")

    token = set_trace_id("trace-ai-unit-001")
    try:
        assert get_trace_id() == "trace-ai-unit-001"
        headers = build_trace_headers({"x-custom": "1"})
        assert headers["x-trace-id"] == "trace-ai-unit-001"
        assert headers["x-request-id"] == "trace-ai-unit-001"
        assert headers["x-custom"] == "1"

        formatter = JsonLogFormatter("ai-service")
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="stream rtsp://camuser:campass@192.168.1.10/live",
            args=(),
            exc_info=None,
        )
        parsed = json.loads(formatter.format(record))
        assert parsed["service"] == "ai-service"
        assert parsed["traceId"] == "trace-ai-unit-001"
        assert "campass" not in parsed["message"]
        assert "[REDACTED]:[REDACTED]@" in parsed["message"]
    finally:
        reset_trace_id(token)


def test_kafka_publisher_propagates_trace_id_in_envelope_and_headers() -> None:
    captured: dict = {}
    mock_producer = MagicMock()

    def _produce(**kwargs):
        captured.update(kwargs)

    mock_producer.produce.side_effect = _produce
    token = set_trace_id("trace-kafka-ai-002")
    try:
        with patch.object(kafka_publisher, "get_producer", return_value=mock_producer):
            kafka_publisher.publish_violation(_sample_event())
    finally:
        reset_trace_id(token)

    envelope = json.loads(captured["value"].decode("utf-8"))
    assert envelope["traceId"] == "trace-kafka-ai-002"
    hdr_map = dict(captured["headers"])
    assert hdr_map["x-trace-id"] == b"trace-kafka-ai-002"
    assert hdr_map["x-request-id"] == b"trace-kafka-ai-002"


def test_http_publisher_includes_trace_headers() -> None:
    token = set_trace_id("trace-http-ai-003")
    try:
        headers = http_publisher._build_internal_headers()
    finally:
        reset_trace_id(token)
    assert headers["x-trace-id"] == "trace-http-ai-003"
    assert headers["x-request-id"] == "trace-http-ai-003"


def test_fastapi_trace_echo_and_prometheus_metrics_endpoint(monkeypatch) -> None:
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    client = TestClient(app, base_url="http://localhost")

    health_resp = client.get("/health", headers={"X-Trace-Id": "trace-fastapi-004"})
    assert health_resp.status_code == 200
    assert health_resp.headers.get("X-Trace-Id") == "trace-fastapi-004"
    assert health_resp.headers.get("X-Request-Id") == "trace-fastapi-004"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "ai_http_requests_total" in metrics_resp.text
    assert "ai_active_camera_sessions" in metrics_resp.text
    assert "ai_violations_emitted_total" in metrics_resp.text

    monkeypatch.setenv("METRICS_TOKEN", "ai-metrics-secret")
    assert client.get("/metrics").status_code == 403
    ok_resp = client.get("/metrics", headers={"Authorization": "Bearer ai-metrics-secret"})
    assert ok_resp.status_code == 200
