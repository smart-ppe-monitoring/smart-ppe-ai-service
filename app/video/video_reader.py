import os
from pathlib import Path
import re
import time
from typing import Optional
from urllib.parse import urlparse

import cv2

from app import config
from app.video.stream_security import (
    resolve_safe_http_stream_redirects,
    validate_stream_url_safety,
)


def _ensure_ssl_cert_file() -> Optional[str]:
    """Đảm bảo OpenSSL/FFmpeg trong manylinux wheel tìm đúng CA bundle trên Debian container."""
    existing = os.environ.get("SSL_CERT_FILE", "").strip()
    if existing and Path(existing).is_file():
        return existing

    for candidate in ("/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/cert.pem"):
        if Path(candidate).is_file():
            os.environ["SSL_CERT_FILE"] = candidate
            return candidate

    try:
        import certifi

        cert_path = certifi.where()
        if cert_path and Path(cert_path).is_file():
            os.environ["SSL_CERT_FILE"] = cert_path
            return cert_path
    except Exception:
        pass
    return None


_ensure_ssl_cert_file()


class VideoSourceError(Exception):
    """Không mở được nguồn video hoặc lỗi nghiêm trọng khi đọc."""


YOUTUBE_ALLOWED_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}


def is_youtube_url(url: str) -> bool:
    """Check if the given string is a safe and supported YouTube URL."""
    if not isinstance(url, str):
        return False
    src_str = url.strip()
    try:
        parsed = urlparse(src_str)
        if parsed.scheme.lower() not in ("http", "https"):
            return False
        hostname = (parsed.hostname or "").lower()
        return hostname in YOUTUBE_ALLOWED_HOSTS
    except Exception:
        return False


def resolve_youtube_url(url: str) -> str:
    """Resolve direct video/live stream URL from YouTube safely using yt-dlp."""
    if not is_youtube_url(url):
        raise VideoSourceError(f"URL YouTube không an toàn hoặc không được hỗ trợ: {mask_source(url)}")
    try:
        import yt_dlp  # type: ignore[import-untyped]
        ydl_opts = {
            "format": "bestvideo[ext=mp4][height<=720]/bestvideo[height<=720]/bestvideo/best[ext=mp4]/best",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "extract_flat": False,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            stream_url = info.get("url")
            if not stream_url:
                raise VideoSourceError(f"Không thể lấy luồng video từ YouTube: {mask_source(url)}")
            return stream_url
    except Exception as e:
        if isinstance(e, VideoSourceError):
            raise
        raise VideoSourceError(f"Lỗi phân giải YouTube qua yt-dlp: {e}")


def mask_source(source) -> str:
    """Mask credentials in RTSP/HTTP URL string."""
    if isinstance(source, str):
        return re.sub(r"://([^:@/\s]+):([^/\s]+)@([^/@\s]+)", r"://\1:***@\3", source)
    return str(source)


class VideoReader:
    """Iterator đọc frame tuần tự từ một nguồn video."""

    def __init__(
        self,
        source,
        empty_frame_tolerance=None,
        resolve_youtube=True,
        trusted_internal_media: bool = False,
    ):
        resolved = config.resolve_source(source)
        self.source = resolved if resolved is not None else config.DEFAULT_SOURCE
        if not self.source and self.source != 0:
            raise VideoSourceError(
                "Chưa cấu hình nguồn video. Đặt biến môi trường VIDEO_SOURCE "
                "hoặc truyền --source."
            )
        self.original_source = self.source
        if resolve_youtube and is_youtube_url(self.source):
            self.source = resolve_youtube_url(self.source)

        self.empty_frame_tolerance = (
            empty_frame_tolerance
            if empty_frame_tolerance is not None
            else config.EMPTY_FRAME_TOLERANCE
        )
        self._cap = None
        self.trusted_internal_media = bool(trusted_internal_media)
        src_str = str(self.source).strip().lower()
        stream_protocols = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "rtmps://", "rtsp:")
        self._is_stream = (
            isinstance(self.source, int)
            or src_str.startswith(stream_protocols)
            or ".m3u8" in src_str
            or is_youtube_url(self.original_source)
        )
        self._opened = False
        self._frames_read = 0
        self._empty_streak = 0

    # ---------- mở / đóng ----------

    def open(self):
        if self._opened:
            return self
        _ensure_ssl_cert_file()
        allowed_hosts = set(getattr(config, "LIVE_ALLOWED_RTSP_HOSTS", set()) or set())
        allowed_cidrs = list(getattr(config, "LIVE_ALLOWED_RTSP_CIDRS", []) or [])
        if isinstance(self.source, str):
            src_stripped = self.source.strip()
            src_lower = src_stripped.lower()
            if src_lower.startswith(("rtsp://", "rtsps://")):
                try:
                    validate_stream_url_safety(
                        src_stripped,
                        allowed_rtsp_hosts=allowed_hosts,
                        allowed_rtsp_cidrs=allowed_cidrs,
                        trusted_internal_media=self.trusted_internal_media,
                    )
                except ValueError as exc:
                    raise VideoSourceError(str(exc)) from exc
                os.environ.setdefault(
                    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                    "rtsp_transport;tcp|stimeout;5000000",
                )
            elif src_lower.startswith(("http://", "https://")) and not is_youtube_url(
                str(self.original_source)
            ):
                try:
                    self.source = resolve_safe_http_stream_redirects(
                        src_stripped,
                        allowed_rtsp_hosts=None,
                        allowed_rtsp_cidrs=None,
                        trusted_internal_media=self.trusted_internal_media,
                    )
                except ValueError as exc:
                    raise VideoSourceError(str(exc)) from exc
        if self._is_stream and not isinstance(self.source, int):
            cap_params: list[int] = []
            for prop_name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
                prop_id = getattr(cv2, prop_name, None)
                if isinstance(prop_id, int):
                    cap_params.extend([prop_id, 5000])
            if cap_params:
                try:
                    self._cap = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG, cap_params)
                except TypeError:
                    self._cap = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG)
            else:
                self._cap = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG)
            for prop_name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
                prop_id = getattr(cv2, prop_name, None)
                if prop_id is not None:
                    try:
                        self._cap.set(prop_id, 5000)
                    except Exception:
                        pass
        else:
            self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            self._cap.release()
            raise VideoSourceError(
                f"Không mở được nguồn video: {mask_source(self.source)!r}. "
                "Kiểm tra đường dẫn file, quyền truy cập hoặc URL RTSP/index webcam."
            )
        self._opened = True
        return self

    def release(self):
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._opened = False

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        self.release()

    # ---------- thông tin nguồn ----------

    @property
    def is_stream(self) -> bool:
        return self._is_stream

    @property
    def fps(self):
        fps = self._cap.get(cv2.CAP_PROP_FPS) if self._opened else 0.0
        return fps if fps and fps > 0 else config.FALLBACK_FPS

    @property
    def frame_count(self):
        if not self._opened or self._is_stream:
            return None
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return n if n > 0 else None

    @property
    def size(self):
        if not self._opened:
            return None
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    # ---------- đọc frame ----------

    def read(self):
        """Trả về (frame_number, frame); frame=None khi hết video."""
        if not self._opened:
            raise VideoSourceError("Chưa mở nguồn video — gọi open() hoặc dùng with.")

        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._empty_streak += 1
                if not self._is_stream or self._empty_streak > self.empty_frame_tolerance:
                    return None  # hết file, hoặc stream mất tín hiệu quá lâu
                continue  # stream: bỏ qua frame rỗng thoáng qua
            self._empty_streak = 0
            self._frames_read += 1
            return self._frames_read, frame

    def __iter__(self):
        return self

    def __next__(self):
        item = self.read()
        if item is None:
            raise StopIteration
        return item


def read_and_report(source, show_every=100):
    """Chạy thử VI-01: đọc hết nguồn, in thông tin và tốc độ đọc thực tế."""
    with VideoReader(source) as reader:
        print(f"Nguồn       : {mask_source(reader.source)}")
        print(f"Kích thước  : {reader.size[0]}x{reader.size[1]}" if reader.size else "Kích thước  : N/A")
        print(f"FPS khai báo: {reader.fps:.2f} | Tổng frame (file): {reader.frame_count}")
        t0 = time.time()
        last = None
        for num, frame in reader:
            last = num
            if show_every and num % show_every == 0:
                print(f"  frame {num:>6} — {frame.shape[1]}x{frame.shape[0]}")
        elapsed = time.time() - t0
        n = last or 0
        print(f"Đọc xong    : {n} frame trong {elapsed:.2f}s "
              f"({n / elapsed:.1f} frame/s thực tế)" if n else "Không đọc được frame nào.")
