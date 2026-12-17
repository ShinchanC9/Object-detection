"""Reconnectable OpenCV capture for an ESP32-CAM MJPEG stream."""

from __future__ import annotations

import time
from typing import Optional, Union

import cv2
import numpy as np


VideoSource = Union[str, int]


class ESP32Camera:
    """Read frames from an ESP32-CAM HTTP stream, retrying on failures.

    The source is normally an ESP32-CAM URL such as
    ``http://192.168.1.50:81/stream``. An integer source can be used to test
    with a local USB webcam (for example, ``0``).
    """

    def __init__(
        self,
        source: VideoSource,
        max_width: int = 640,
        reconnect_delay: float = 2.0,
    ) -> None:
        self.source = source
        self.max_width = max_width
        self.reconnect_delay = reconnect_delay
        self._capture: Optional[cv2.VideoCapture] = None
        self._last_warning = 0.0

    def open(self) -> bool:
        """Open the stream. Returns False when the camera is unreachable."""
        self.release()
        try:
            capture = cv2.VideoCapture(self.source)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                capture.release()
                self._warn("Unable to connect to camera stream; retrying...")
                return False
            self._capture = capture
            print(f"[camera] Connected: {self.source}")
            return True
        except cv2.error as exc:
            self._warn(f"OpenCV could not open the camera stream: {exc}")
            return False

    def read(self) -> Optional[np.ndarray]:
        """Return the next resized frame, or None while reconnecting."""
        if self._capture is None and not self.open():
            time.sleep(self.reconnect_delay)
            return None

        assert self._capture is not None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            self._warn("Lost camera stream; reconnecting...")
            self.release()
            time.sleep(self.reconnect_delay)
            self.open()
            return None

        if self.max_width > 0 and frame.shape[1] > self.max_width:
            scale = self.max_width / frame.shape[1]
            new_size = (self.max_width, max(1, int(frame.shape[0] * scale)))
            frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

        return frame

    def _warn(self, message: str) -> None:
        # Avoid filling the terminal when a camera is offline for a long time.
        now = time.monotonic()
        if now - self._last_warning >= 5.0:
            print(f"[camera] {message}")
            self._last_warning = now

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "ESP32Camera":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
