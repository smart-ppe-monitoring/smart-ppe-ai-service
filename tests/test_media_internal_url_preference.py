"""Regression: AI phải đọc video camera riêng tư qua internalUrl (mạng Docker), không qua public endpoint.

Khi chạy local, presignedUrl dùng PPE_MINIO_PUBLIC_ENDPOINT=http://localhost:9000 (cho trình duyệt),
nhưng bên trong container ai_service host "localhost" bị chặn chống SSRF -> VideoSourceError.
"""

from __future__ import annotations

from app.clients.backend_client import pick_media_video_stream_url
from app.video.stream_security import _is_blocked_stream_host

INTERNAL = "http://ppe-minio:9000/ppe-evidences/camera-videos/a.mp4?X-Amz-Signature=int"
PUBLIC_LOCAL = "http://localhost:9000/ppe-evidences/camera-videos/a.mp4?X-Amz-Signature=pub"


def test_prefers_internal_url_over_public_presigned_url():
    info = {"internalUrl": INTERNAL, "presignedUrl": PUBLIC_LOCAL}
    assert pick_media_video_stream_url(info) == INTERNAL


def test_falls_back_to_presigned_url_when_internal_missing_or_invalid():
    assert pick_media_video_stream_url({"presignedUrl": PUBLIC_LOCAL}) == PUBLIC_LOCAL
    assert pick_media_video_stream_url({"internalUrl": "", "presignedUrl": PUBLIC_LOCAL}) == PUBLIC_LOCAL
    assert pick_media_video_stream_url({"internalUrl": "file:///etc/passwd", "presignedUrl": PUBLIC_LOCAL}) == PUBLIC_LOCAL


def test_returns_none_when_no_usable_url():
    assert pick_media_video_stream_url({}) is None
    assert pick_media_video_stream_url({"internalUrl": None, "presignedUrl": 123}) is None


def test_internal_minio_host_allowed_only_as_trusted_media_while_localhost_stays_blocked():
    assert _is_blocked_stream_host("ppe-minio", trusted_internal_media=True) is False
    assert _is_blocked_stream_host("localhost", trusted_internal_media=True) is True
    assert _is_blocked_stream_host("ppe-minio", trusted_internal_media=False) is True
