"""Low-latency ESP32-CAM (GC2145) MJPEG stream client, controller, and FPS benchmarker.

Designed for AI Smart Spectacles (Member 1) to provide:
1. Zero-lag latest-frame access for Member 2 (YOLOv8) and Member 4 (Integration).
2. On-demand high-resolution capture for Member 3 (EasyOCR).
3. Automatic reconnection, runtime resolution/quality tuning, and FPS benchmarking.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import threading
import time
from typing import Any, Optional
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

import cv2
import numpy as np


DEFAULT_STREAM_URL = "http://10.99.45.71:81/stream"


@dataclass(frozen=True)
class BenchmarkResult:
    """Measured streaming metrics for one (framesize, quality) configuration."""

    framesize: str
    quality: int
    width: int
    height: int
    fps: float
    avg_kb: float
    esp_encode_ms: Optional[float]
    status: str


class ESP32CameraStream:
    """Background MJPEG reader + HTTP controller for the ESP32 GC2145 firmware."""

    def __init__(
        self,
        stream_url: str = DEFAULT_STREAM_URL,
        connect_timeout: float = 5.0,
        reconnect_delay: float = 1.0,
    ) -> None:
        self.stream_url = stream_url
        self.base_url = self._derive_base_url(stream_url)
        self.connect_timeout = connect_timeout
        self.reconnect_delay = reconnect_delay

        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_id: int = 0
        self._latest_bytes: int = 0
        self._last_frame_ts: float = 0.0
        self._fps: float = 0.0
        self._connected: bool = False
        self._last_error: Optional[str] = None

    @staticmethod
    def _derive_base_url(stream_url: str) -> str:
        parsed = urlparse(stream_url)
        scheme = parsed.scheme or "http"
        host = parsed.hostname or "192.168.4.1"
        return f"{scheme}://{host}"

    def start(self) -> "ESP32CameraStream":
        """Start the background MJPEG reader thread."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the background reader thread."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._connected = False

    def __enter__(self) -> "ESP32CameraStream":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def fps(self) -> float:
        return round(self._fps, 2)

    @property
    def last_frame_kb(self) -> float:
        return round(self._latest_bytes / 1024.0, 2)

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def read(self, timeout: float = 2.0) -> tuple[bool, Optional[np.ndarray]]:
        """Return (True, latest_BGR_frame) matching cv2.VideoCapture.read() semantics."""
        if self._thread is None or not self._thread.is_alive():
            self.start()
        if self._latest_frame is None:
            self._frame_event.wait(timeout=timeout)
        with self._lock:
            if self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def read_new(self, last_id: int, timeout: float = 2.0) -> tuple[bool, Optional[np.ndarray], int]:
        """Wait for a newer frame than `last_id` to avoid processing duplicate frames."""
        deadline = time.monotonic() + timeout
        while not self._stop_event.is_set():
            with self._lock:
                if self._latest_frame is not None and self._latest_frame_id > last_id:
                    return True, self._latest_frame.copy(), self._latest_frame_id
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, None, last_id
            self._frame_event.clear()
            self._frame_event.wait(timeout=min(remaining, 0.25))
        return False, None, last_id

    def get_status(self) -> dict[str, Any]:
        """Fetch JSON telemetry from ESP32 /status endpoint."""
        with urlopen(f"{self.base_url}/status", timeout=self.connect_timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def set_control(self, var: str, val: str | int, timeout: float = 1.5) -> bool:
        """Update an ESP32 camera setting via /control?var=...&val=..."""
        url = f"{self.base_url}/control?var={var}&val={val}"
        try:
            with urlopen(url, timeout=timeout) as resp:
                return resp.status == 200
        except (URLError, TimeoutError, OSError) as exc:
            self._last_error = str(exc)
            return False

    def set_framesize(self, framesize: str) -> bool:
        """Change streaming frame size (qqvga, qvga, cif, hvga, vga, svga)."""
        return self.set_control("framesize", framesize.lower())

    def set_quality(self, quality: int) -> bool:
        """Set JPEG encoding quality (10..100; 60-75 recommended for GC2145)."""
        return self.set_control("quality", int(quality))

    def capture_ocr_frame(self, resolution: str = "vga") -> Optional[np.ndarray]:
        """Grab an on-demand high-resolution JPEG snapshot for Member 3's OCR."""
        url = f"{self.base_url}/capture?res={resolution.lower()}"
        with urlopen(url, timeout=max(self.connect_timeout, 8.0)) as resp:
            data = resp.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._read_mjpeg_stream()
            except Exception as exc:
                self._connected = False
                self._last_error = str(exc)
                if not self._stop_event.is_set():
                    time.sleep(self.reconnect_delay)

    def _read_mjpeg_stream(self) -> None:
        buffer = bytearray()
        fps_count = 0
        fps_start = time.monotonic()

        with urlopen(self.stream_url, timeout=self.connect_timeout) as stream:
            self._connected = True
            self._last_error = None

            while not self._stop_event.is_set():
                chunk = stream.read(8192)
                if not chunk:
                    break
                buffer.extend(chunk)

                # Extract complete JPEG frames bounded by SOI (0xFFD8) and EOI (0xFFD9)
                while True:
                    soi = buffer.find(b"\xff\xd8")
                    if soi == -1:
                        if len(buffer) > 262144:
                            buffer.clear()
                        break
                    eoi = buffer.find(b"\xff\xd9", soi + 2)
                    if eoi == -1:
                        if soi > 0:
                            del buffer[:soi]
                        break

                    jpg_bytes = bytes(buffer[soi : eoi + 2])
                    del buffer[: eoi + 2]

                    frame = cv2.imdecode(
                        np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
                    )
                    if frame is None:
                        continue

                    now = time.monotonic()
                    with self._lock:
                        self._latest_frame = frame
                        self._latest_frame_id += 1
                        self._latest_bytes = len(jpg_bytes)
                        self._last_frame_ts = now
                    self._frame_event.set()

                    fps_count += 1
                    elapsed = now - fps_start
                    if elapsed >= 1.0:
                        self._fps = fps_count / elapsed
                        fps_count = 0
                        fps_start = now


def benchmark_camera(
    stream_url: str = DEFAULT_STREAM_URL,
    resolutions: tuple[str, ...] = ("qqvga", "qvga", "cif", "hvga", "vga", "svga"),
    quality: int = 70,
    seconds_per_mode: float = 4.0,
) -> list[BenchmarkResult]:
    """Measure real FPS, frame size, and ESP32 encode time across frame sizes."""
    results: list[BenchmarkResult] = []

    with ESP32CameraStream(stream_url=stream_url) as cam:
        cam.set_quality(quality)
        for res in resolutions:
            ok = cam.set_framesize(res)
            if not ok:
                results.append(
                    BenchmarkResult(res, quality, 0, 0, 0.0, 0.0, None, "rejected_or_no_psram")
                )
                continue

            # Allow 1s settle time for sensor buffer flush
            time.sleep(1.0)
            frame_count = 0
            total_kb = 0.0
            last_id = 0
            width = 0
            height = 0
            t_start = time.monotonic()

            while time.monotonic() - t_start < seconds_per_mode:
                got, frame, last_id = cam.read_new(last_id, timeout=1.5)
                if not got or frame is None:
                    continue
                height, width = frame.shape[:2]
                frame_count += 1
                total_kb += cam.last_frame_kb

            elapsed = max(time.monotonic() - t_start, 1e-6)
            fps = round(frame_count / elapsed, 2)
            avg_kb = round(total_kb / frame_count, 2) if frame_count else 0.0

            encode_ms: Optional[float] = None
            try:
                status = cam.get_status()
                encode_ms = float(status.get("encode_ms", 0))
            except Exception:
                pass

            results.append(
                BenchmarkResult(
                    framesize=res.upper(),
                    quality=quality,
                    width=width,
                    height=height,
                    fps=fps,
                    avg_kb=avg_kb,
                    esp_encode_ms=encode_ms,
                    status="ok" if frame_count > 0 else "no_frames",
                )
            )
    return results


def _run_preview(stream_url: str) -> None:
    window_name = "SmartSpectacles - ESP32 GC2145"
    print(f"Connecting to {stream_url} ...")
    print("Keys: [1] QQVGA  [2] QVGA  [3] CIF  [4] HVGA  [5] VGA  [s] OCR Snapshot  [q] Quit")
    key_to_res = {
        ord("1"): "qqvga",
        ord("2"): "qvga",
        ord("3"): "cif",
        ord("4"): "hvga",
        ord("5"): "vga",
    }

    with ESP32CameraStream(stream_url=stream_url, connect_timeout=3.0) as cam:
        try:
            status = cam.get_status()
            print(
                f"ESP32 reachable: sensor={status.get('sensor')} "
                f"psram={status.get('psram')} framesize={status.get('framesize')}"
            )
        except Exception as exc:
            print(f"[WARNING] Cannot reach {cam.base_url}/status ({exc}).")
            print("Check that your laptop and ESP32 are on the same Wi-Fi and the IP has not changed.")

        last_id = 0
        latest_display: Optional[np.ndarray] = None
        while True:
            ok, frame, last_id = cam.read_new(last_id, timeout=0.05)
            if ok and frame is not None:
                latest_display = frame

            if latest_display is not None and cam.is_connected:
                display = latest_display.copy()
                h, w = display.shape[:2]
                overlay = f"{w}x{h} | {cam.fps:.1f} FPS | {cam.last_frame_kb:.1f} KB"
                cv2.putText(
                    display,
                    overlay,
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow(window_name, display)
            else:
                blank = np.zeros((240, 440, 3), dtype=np.uint8)
                cv2.putText(
                    blank,
                    f"Waiting for stream... ({cam.last_error or 'connecting'})",
                    (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 180, 255),
                    1,
                )
                cv2.putText(
                    blank,
                    "Press 'q' to quit",
                    (10, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 200),
                    1,
                )
                cv2.imshow(window_name, blank)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in key_to_res:
                target = key_to_res[key]
                print(f"Switching resolution -> {target.upper()} : {cam.set_framesize(target)}")
            elif key == ord("s"):
                print("Capturing VGA snapshot for OCR test...")
                try:
                    snap = cam.capture_ocr_frame("vga")
                    if snap is not None:
                        cv2.imwrite("ocr_snapshot_test.jpg", snap)
                        print(f"Saved ocr_snapshot_test.jpg ({snap.shape[1]}x{snap.shape[0]})")
                except Exception as exc:
                    print(f"Snapshot failed: {exc}")

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="ESP32 GC2145 Camera Stream & FPS Benchmarker")
    parser.add_argument("--url", default=DEFAULT_STREAM_URL, help="ESP32 MJPEG stream URL")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark FPS across frame sizes")
    parser.add_argument("--quality", type=int, default=70, help="JPEG quality 10..100 (default 70)")
    parser.add_argument("--seconds", type=float, default=4.0, help="Seconds per resolution test")
    args = parser.parse_args()

    if args.benchmark:
        print(f"Benchmarking {args.url} (JPEG quality={args.quality})...")
        rows = benchmark_camera(args.url, quality=args.quality, seconds_per_mode=args.seconds)
        print("\nResolution | Size      | FPS   | Avg KB | ESP Encode (ms) | Status")
        print("-" * 72)
        for r in rows:
            size_str = f"{r.width}x{r.height}" if r.width else "-"
            enc_str = f"{r.esp_encode_ms:.0f}" if r.esp_encode_ms is not None else "-"
            print(
                f"{r.framesize:<10} | {size_str:<9} | {r.fps:<5.2f} | {r.avg_kb:<6.1f} | "
                f"{enc_str:<15} | {r.status}"
            )
    else:
        _run_preview(args.url)


if __name__ == "__main__":
    main()
