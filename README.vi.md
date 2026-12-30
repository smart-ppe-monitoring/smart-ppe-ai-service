# smart-ppe-ai-service

[English](./README.md) | **Tiếng Việt**

Dịch vụ **Thị giác Máy tính & Động cơ Quy tắc An toàn** thời gian thực của nền tảng **Smart PPE Monitoring**, xây dựng trên **Python**, **FastAPI**, **Ultralytics YOLO11** và **Isolated ByteTrack**.

> Thuộc tổ chức [`smart-ppe-monitoring`](https://github.com/smart-ppe-monitoring). Xem [ADR-004: Shared-VRAM Multi-Model AI & Isolated ByteTrack](https://github.com/smart-ppe-monitoring/smart-ppe-infra/blob/develop/docs/adr/004-shared-vram-multi-model-ai-and-isolated-bytetrack.md).

---

## Đường ống Xử lý

```mermaid
flowchart LR
    Src["RTSP / HLS / MinIO / Video"] --> Reader["VideoReader<br/>(Chống SSRF · Ẩn RTSP)"]
    Reader --> Models["Registry Mô hình Dùng chung<br/>(YOLO11 · Multi-Model VRAM)"]
    Models --> Tracker["_IsolatedBYTETracker<br/>(Tách theo cameraId)"]
    Tracker --> Assoc["Ghép nối theo vùng cơ thể<br/>(đầu/mặt/thân/tay/chân)"]
    Assoc --> Engine["Strategy Rule Engine<br/>(Xác nhận thời gian + Chống trùng)"]
    Engine --> Evidence["Tải ảnh lên MinIO Private<br/>(ppe-evidences)"]
    Engine --> Pub["Kafka Producer (theo partition)<br/>+ SQLite Offline Buffer / DLQ"]
    Hot["Redis / Kafka Hot-Reload"] -.->|"Reset chọn lọc"| Engine
```

## Tính năng Chính

- **Chia sẻ VRAM & Cô lập ByteTrack:** Tách trạng thái theo dõi `_IsolatedBYTETracker` theo từng `cameraId` khỏi trọng số YOLO dùng chung, tránh lẫn ID đối tượng giữa các camera.
- **Strategy Rule Engine đa mô hình (`app/rules/strategies/`):** Hỗ trợ `PPE_BODY_REGION`, `POLYGON_ROI`, `STANDALONE_EVENT` và `POSE_BEHAVIOR`.
- **Danh mục động & Đồng bộ nóng chọn lọc:** Lắng nghe `ppe.rules.updated`, `ppe.catalog.updated`, `ppe.ai_model.deployed` qua Redis Pub/Sub / Kafka (kèm HTTP pull fallback); chỉ reset bộ đếm thời gian của đúng quy tắc vừa thay đổi.
- **Phân mảnh (Sharding) AI Worker:** Chia camera không trùng lặp khi chạy nhiều replica AI worker và tự cân bằng lại khi cụm thay đổi.
- **Phát luồng trực tiếp tách nhịp:** Tách biệt `target_fps` hiển thị và `ai_fps` quét AI bằng cached overlay; cung cấp `GET /api/live/{camera_id}/stream` (MJPEG) và `GET /api/live/{camera_id}/snapshot`.
- **Độ tin cậy & Bảo mật:** Sự kiện Kafka có partition `key=cameraId`, `schemaVersion="3.0"`, bộ đệm SQLite offline kèm DLQ theo từng dòng, giới hạn bước nhảy thời gian khi reconnect, ẩn mật khẩu RTSP, kiểm tra magic bytes khi upload, chạy container bằng user không đặc quyền (`appuser`) và kiểm tra thu hồi JWT qua Redis.

---

## Cài đặt & Kiểm thử

```bash
python -m venv venv
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env

# Chạy FastAPI server
uvicorn app.server:app --host 0.0.0.0 --port 8000

# Kiểm tra type & chạy automated tests
python -m mypy app --ignore-missing-imports
python -m pytest -q
```
