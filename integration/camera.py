"""Camera input for Member 1's ESP32-CAM stream (or a webcam / video file / synthetic frames).

``CameraStream`` reads frames on a background thread and keeps only the newest
one, so slow consumers (object detection, OCR) never process a backlog of old
frames. It reconnects automatically and reports connect/disconnect events.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional, Union

import cv2
import numpy as np

from config import CAMERA_RECONNECT_DELAY_SEC, CAMERA_STALE_SEC

StatusCallback = Callable[[str], None]  # receives "camera_connected" / "camera_disconnected"


def parse_source(source: Union[str, int]) -> Union[str, int]:
    """'0' -> webcam index 0; URLs and file paths are returned unchanged."""
    if isinstance(source, str) and source.strip().isdigit():
        return int(source)
    return source


class CameraStream:
    """Threaded, self-reconnecting frame grabber built on ``cv2.VideoCapture``."""

    def __init__(
        self,
        source: Union[str, int],
        on_status: Optional[StatusCallback] = None,
        reconnect_delay: float = CAMERA_RECONNECT_DELAY_SEC,
        stale_after: float = CAMERA_STALE_SEC,
        burst_size: int = 5,
    ) -> None:
        self.source = parse_source(source)
        self.on_status = on_status
        self.reconnect_delay = reconnect_delay
        self.stale_after = stale_after
        self._recent: deque[np.ndarray] = deque(maxlen=max(1, burst_size))
        self._lock = threading.Lock()
        self._frame_time = 0.0
        self._frame_id = 0
        self._connected: Optional[bool] = None  # None = unknown, so the first state is always reported
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.frames_read = 0

    def start(self) -> "CameraStream":
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    @property
    def connected(self) -> bool:
        return bool(self._connected) and (time.monotonic() - self._frame_time) < self.stale_after

    def _set_connected(self, value: bool) -> None:
        if value != self._connected:
            self._connected = value
            if self.on_status is not None:
                self.on_status("camera_connected" if value else "camera_disconnected")

    def _loop(self) -> None:
        while self._running:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                cap.release()
                self._set_connected(False)
                self._sleep(self.reconnect_delay)
                continue
            try:
                last_ok = time.monotonic()
                while self._running:
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        with self._lock:
                            self._recent.append(frame)
                            self._frame_time = last_ok = time.monotonic()
                            self._frame_id += 1
                        self.frames_read += 1
                        self._set_connected(True)
                    elif time.monotonic() - last_ok > self.stale_after:
                        break  # stream stalled: reopen it
                    else:
                        time.sleep(0.01)
            finally:
                cap.release()
            if self._running:
                self._set_connected(False)
                self._sleep(self.reconnect_delay)

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while self._running and time.monotonic() < end:
            time.sleep(0.05)

    def get_latest(self) -> tuple[Optional[np.ndarray], int]:
        """Return (newest frame or None if stale/disconnected, frame id)."""
        with self._lock:
            if not self._recent or (time.monotonic() - self._frame_time) > self.stale_after:
                return None, self._frame_id
            return self._recent[-1], self._frame_id

    def get_latest_timed(self) -> tuple[Optional[np.ndarray], int, float]:
        """(newest frame or None, frame id, monotonic time it arrived): for latency tracking."""
        with self._lock:
            if not self._recent or (time.monotonic() - self._frame_time) > self.stale_after:
                return None, self._frame_id, self._frame_time
            return self._recent[-1], self._frame_id, self._frame_time

    def get_burst(self) -> list[np.ndarray]:
        """Recent frames for Member 3's ``TextReader.select_suitable_frame``."""
        with self._lock:
            if (time.monotonic() - self._frame_time) > self.stale_after:
                return []
            return list(self._recent)


class SyntheticCamera(CameraStream):
    """Generates simple frames so the full pipeline runs without any camera."""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 15.0, **kwargs) -> None:
        super().__init__(source="synthetic", **kwargs)
        self.width, self.height, self.fps = width, height, fps

    def _loop(self) -> None:
        period = 1.0 / self.fps
        while self._running:
            frame = np.full((self.height, self.width, 3), 90, dtype=np.uint8)
            t = self._frame_id
            x = int((np.sin(t / 15.0) * 0.4 + 0.5) * self.width)
            cv2.rectangle(frame, (x - 60, 120), (x + 60, 420), (40, 160, 220), -1)
            cv2.putText(frame, "EXIT", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
            with self._lock:
                self._recent.append(frame)
                self._frame_time = time.monotonic()
                self._frame_id += 1
            self.frames_read += 1
            self._set_connected(True)
            self._sleep(period)


def create_camera(source: Union[str, int], on_status: Optional[StatusCallback] = None) -> CameraStream:
    if str(source).lower() in ("synthetic", "sim", "simulate"):
        return SyntheticCamera(on_status=on_status)
    return CameraStream(source, on_status=on_status)
