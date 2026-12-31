"""
Pydantic schema cho Violation Event — Contract 2.1.0-PPE-STABLE.
Mọi payload gửi về Backend (Kafka hoặc HTTP) phải validate qua model này.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, HttpUrl, Field, ConfigDict, model_serializer
from app.constants import (
    CONTRACT_VERSION,
    DEFAULT_FRAME_WIDTH,
    DEFAULT_FRAME_HEIGHT,
    SCHEMA_VERSION,
    SEVERITY_HIGH,
)


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class FrameResolution(BaseModel):
    width: int = DEFAULT_FRAME_WIDTH
    height: int = DEFAULT_FRAME_HEIGHT


class Evidence(BaseModel):
    snapshotUrl: str          # Must be a valid HTTP URL accessible from MinIO
    referenceSnapshotUrl: Optional[str] = None  # URL ảnh đối chứng chụp trước đó
    rawSnapshotUrl: Optional[str] = None        # URL ảnh gốc sạch (không vẽ overlay/bbox)
    clipUrl: Optional[str] = None
    objectKey: Optional[str] = None
    referenceObjectKey: Optional[str] = None
    rawObjectKey: Optional[str] = None
    checksum: Optional[str] = None
    referenceChecksum: Optional[str] = None
    rawChecksum: Optional[str] = None
    rawFileSize: Optional[int] = None
    frameResolution: FrameResolution = Field(default_factory=FrameResolution)

    @model_serializer(mode="wrap")
    def serialize_model(self, handler):
        res = handler(self)
        if isinstance(res, dict):
            for opt_key in (
                "rawSnapshotUrl",
                "objectKey",
                "referenceObjectKey",
                "rawObjectKey",
                "checksum",
                "referenceChecksum",
                "rawChecksum",
                "rawFileSize",
            ):
                if res.get(opt_key) is None:
                    res.pop(opt_key, None)
        return res


class Detection(BaseModel):
    """Single detected object in the frame."""
    classLabel: str = Field(alias="class")   # PERSON | HARD_HAT | SAFETY_VEST
    confidence: float
    box: BoundingBox
    trackId: Optional[int] = None

    model_config = ConfigDict(populate_by_name=True)

    @model_serializer(mode="wrap")
    def serialize_model(self, handler):
        res = handler(self)
        if isinstance(res, dict) and res.get("trackId") is None:
            res.pop("trackId", None)
        return res


class ViolationItem(BaseModel):
    violationType: str        # Use VIOLATION_* constants from constants.py
    severity: str = SEVERITY_HIGH
    description: str = ""
    confidence: float
    box: Optional[BoundingBox] = None


class EventSummary(BaseModel):
    totalPersons: int
    totalViolations: int
    highestSeverity: str


class EventMetadata(BaseModel):
    confirmedDurationMs: int
    cooldownDurationMs: int
    model: str = ""
    contractVersion: str = CONTRACT_VERSION
    schemaVersion: str = SCHEMA_VERSION
    modelVersionId: Optional[str] = None
    zoneId: Optional[str] = None
    ruleCategory: Optional[str] = None

    @model_serializer(mode="wrap")
    def serialize_model(self, handler):
        res = handler(self)
        if isinstance(res, dict):
            for opt_key in ("modelVersionId", "zoneId", "ruleCategory"):
                if res.get(opt_key) is None:
                    res.pop(opt_key, None)
        return res


class ViolationEvent(BaseModel):
    """
    Root model for a violation event payload (HTTP body or Kafka message payload).
    Corresponds to Contract 2.1.0-PPE-STABLE § 4.1 / 4.2.
    """
    cameraCode: str
    timestamp: str            # ISO 8601 UTC e.g. "2026-10-13T08:30:00.000Z"
    evidence: Evidence
    detections: List[Detection]
    violations: List[ViolationItem]
    summary: Optional[EventSummary] = None
    metadata: Optional[EventMetadata] = None
    eventId: Optional[str] = None
    siteId: Optional[str] = None
    cameraId: Optional[str] = None
    siteCode: Optional[str] = None

    @model_serializer(mode="wrap")
    def serialize_model(self, handler):
        res = handler(self)
        if isinstance(res, dict):
            for opt_key in ("eventId", "siteId", "cameraId", "siteCode"):
                if res.get(opt_key) is None:
                    res.pop(opt_key, None)
        return res
