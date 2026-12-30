# smart-ppe-ai-service

**English** | [Tiếng Việt](./README.vi.md)

Real-time **Computer Vision & Safety Rule Worker** for **Smart PPE Monitoring**, built with **Python**, **FastAPI**, **Ultralytics YOLO11**, and **Isolated ByteTrack**.

> Part of [`smart-ppe-monitoring`](https://github.com/smart-ppe-monitoring). See [ADR-004: Shared-VRAM Multi-Model AI & Isolated ByteTrack](https://github.com/smart-ppe-monitoring/smart-ppe-infra/blob/develop/docs/adr/004-shared-vram-multi-model-ai-and-isolated-bytetrack.md) for architectural rationale.

---

## Processing Pipeline

```mermaid
flowchart LR
    Src["RTSP / HLS / MinIO / Video"] --> Reader["VideoReader<br/>(SSRF Guard · Mask RTSP)"]
    Reader --> Models["Shared Model Registry<br/>(YOLO11 · Multi-Model VRAM)"]
    Models --> Tracker["_IsolatedBYTETracker<br/>(State per cameraId)"]
    Tracker --> Assoc["Body-Region Associator<br/>(head/face/torso/hands/feet)"]
    Assoc --> Engine["Strategy Rule Engine<br/>(Temporal Confirm + Dedup)"]
    Engine --> Evidence["MinIO Private Upload<br/>(ppe-evidences)"]
    Engine --> Pub["Kafka Producer (partitioned)<br/>+ SQLite Offline Buffer / DLQ"]
    Hot["Redis / Kafka Hot-Reload"] -.->|"Selective Rule Reset"| Engine
```

## Key Capabilities

- **Shared-VRAM & Isolated Tracking:** Decouples `_IsolatedBYTETracker` state per `cameraId` from shared YOLO weight instances, allowing multiple camera streams to share GPU memory without track-ID cross-contamination.
- **Multi-Model Strategy Engine (`app/rules/strategies/`):**
  - `PPE_BODY_REGION` — Body-region matching (`head`, `face`, `torso`, `hands`, `feet`, `full_body`) supporting both `ABSENCE` and `PRESENCE` modes and ROI scoping.
  - `POLYGON_ROI` — Restricted area intrusion and zone occupancy limits.
  - `STANDALONE_EVENT` — Independent hazards (e.g., smoke/fire).
  - `POSE_BEHAVIOR` — Behavioral rules (e.g., fall detection).
- **Dynamic Catalog & Selective Hot-Reload:** Subscribes to `ppe.rules.updated`, `ppe.catalog.updated`, and `ppe.ai_model.deployed` via Redis Pub/Sub and optional Kafka consumer (with HTTP pull fallback). Updates reset confirmation timers strictly for modified rules while preserving active streaks.
- **Camera Worker Sharding:** Deterministic camera distribution across multiple AI worker replicas with rebalancing on cluster membership changes.
- **Decoupled Pacing & Live API:** Separates `target_fps` display pacing from `ai_fps` inference sampling with cached overlays; serves live MJPEG streams (`GET /api/live/{camera_id}/stream`) and clean snapshots (`GET /api/live/{camera_id}/snapshot`).
- **Reliability & Security:** Partitioned Kafka events (`key=cameraId`, `schemaVersion="3.0"`), bounded SQLite offline buffer with per-row DLQ isolation, delta capping on stream reconnects, RTSP credential masking, magic-byte upload checks, non-root Docker execution (`appuser`), and fail-open Redis JWT revocation checks.

---

## Project Structure

```text
smart-ppe-ai-service/
├── app/
│   ├── association/      # Body-region PPE-to-person associator
│   ├── clients/          # Backend HTTP clients (catalog, rules, media internalUrl preference)
│   ├── detection/        # Shared YOLO adapter & _IsolatedBYTETracker
│   ├── events/           # Kafka publisher, HTTP fallback, SQLite offline buffer, hot-reload subscriber
│   ├── evidence/         # Snapshot rendering & MinIO upload
│   ├── rules/            # Dynamic catalog, schedules, confirmation, deduplication & strategies/
│   ├── schemas/          # Pydantic ViolationEvent contracts
│   ├── video/            # VideoReader, scene-cut detector & visualizer
│   ├── auth.py           # Offline RS256 JWKS verification + Redis revocation check
│   ├── live_engine.py    # Real-time streaming session manager
│   ├── live_sync.py      # Site/camera sync & sharding coordination
│   └── server.py         # FastAPI endpoints
├── models/               # Model weights (.pt / .onnx — excluded from Git)
├── tests/                # Unit, strategy, hot-reload, multi-model & security regression tests
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
└── .env.example
```

---

## Local Setup & Verification

```bash
python -m venv venv
# Linux/macOS: source venv/bin/activate
# Windows:     venv\Scripts\activate

pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env

# Run API server
uvicorn app.server:app --host 0.0.0.0 --port 8000

# Static type checking & automated tests
python -m mypy app --ignore-missing-imports
python -m pytest -q
```

---

## Related Documentation

- [Infrastructure & Deployment (`smart-ppe-infra`)](https://github.com/smart-ppe-monitoring/smart-ppe-infra)
- [ADR-003: Data-Driven Safety Rule Catalog](https://github.com/smart-ppe-monitoring/smart-ppe-infra/blob/develop/docs/adr/003-data-driven-safety-rule-catalog-and-inheritance.md)
- [ADR-004: Shared-VRAM Multi-Model AI & Isolated ByteTrack](https://github.com/smart-ppe-monitoring/smart-ppe-infra/blob/develop/docs/adr/004-shared-vram-multi-model-ai-and-isolated-bytetrack.md)
- [ADR-005: Defense-in-Depth Security Hardening](https://github.com/smart-ppe-monitoring/smart-ppe-infra/blob/develop/docs/adr/005-defense-in-depth-security-hardening.md)
