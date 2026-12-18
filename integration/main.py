"""AI Smart Spectacles: main integration program (Member 4, Task 5).

Connects:  Member 1 camera  ->  Member 2 object detection  ->|
           distance sensor (serial)  ------------------------>|-> Announcer -> AlertManager -> TTS
           Member 3 OCR (on request: key 'r' or hardware button) |

Threads: camera grabber, distance sensor reader, detection loop, OCR worker
(on demand), alert/speech worker, proximity beeper, plus the main thread (display + keyboard).

Latency path for obstacles: sensor reading -> beep (~20 ms) -> pre-rendered spoken
warning (starts in ~50 ms). Objects: every new camera frame is detected (no fixed interval).

Examples (from the project root):
    # Everything simulated: no hardware needed
    python -m integration.main --camera sim --sensor sim --detector sim

    # Real hardware: find the ESP32-CAM (AP 192.168.4.1, spectacles.local, ...) + sensor on COM3
    python -m integration.main --camera auto --sensor COM3

    # Laptop webcam, no sensor, headless, stop after 60 s and save a JSON report
    python -m integration.main --camera 0 --sensor none --no-display --duration 60 --report reports/run.json

Keys (display window, or console + Enter):
    1 = camera only (pause detection)   2 = detection mode
    space / 3 / r = read text           l = read a large board (2x2 tiles)
    a = auto-read text every 4 s        v = voice on/off (obstacle warnings stay on)
    q / Esc = quit
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from config import DETECTION_INTERVAL_SEC, SERIAL_PORT  # noqa: E402
from integration.ai_models import AIPipeline  # noqa: E402
from integration.camera import CameraStream, create_camera  # noqa: E402
from integration.detector import load_detector  # noqa: E402
from integration.distance_sensor import create_sensor  # noqa: E402
from integration.ocr_service import OCRService  # noqa: E402
from config import TTS_RATE, TTS_URGENT_RATE  # noqa: E402
from voice.alert_manager import AlertManager, Priority  # noqa: E402
from voice.announcer import Announcer  # noqa: E402
from voice.audio_output import create_mixer  # noqa: E402
from voice.earcons import ProximityBeeper  # noqa: E402
from voice.phrase_cache import PhraseCache  # noqa: E402
from voice.tts_engine import ClipSpeechEngine, Pyttsx3Engine, SpeechEngine, create_engine  # noqa: E402

MAX_DETECTOR_FAILURES = 5
AUTO_OCR_INTERVAL_SEC = 4.0
MODE_NAMES = {"camera": "CAMERA ONLY", "detect": "DETECTION"}


class SmartSpectaclesApp:
    def __init__(
        self,
        camera_source: str = "auto",
        sensor: str = SERIAL_PORT,
        detector: str = "auto",
        detector_options: Optional[dict[str, Any]] = None,
        tts: str = "auto",
        engine: Optional[SpeechEngine] = None,
        display: bool = True,
        ocr_enabled: bool = True,
        languages: Optional[list[str]] = None,
        log_path: Optional[str] = None,
        ocr_reader: Any = None,
        beeps: bool = True,
        clips: bool = True,
        hazards: str = "none",
        depth: str = "none",
    ) -> None:
        self.display = display
        self._stop = threading.Event()
        self._log_lock = threading.Lock()
        self._log_file = open(log_path, "a", encoding="utf-8") if log_path else None
        self.started_at = time.monotonic()
        self.errors: list[str] = []
        self.detection_runs = 0
        self.last_detections: list[dict[str, Any]] = []
        self._detection_failures = 0
        self._detection_ms: list[float] = []
        self._detection_times: list[float] = []
        self.mode = "detect"
        self.voice_enabled = True
        self.auto_ocr = False
        self._last_auto_ocr = 0.0
        self.last_ocr_text = ""

        # 1. Voice output first, so every later failure can be announced
        self.mixer = None
        self.phrase_cache: Optional[PhraseCache] = None
        self.beeper: Optional[ProximityBeeper] = None
        self.engine = engine or create_engine(tts)
        if engine is None and isinstance(self.engine, Pyttsx3Engine) and (clips or beeps):
            self.mixer = create_mixer()  # None if sounddevice / audio device unavailable
        if self.mixer is not None and clips:
            live = self.engine
            self.phrase_cache = PhraseCache(live.render_to_file, voice_id=live.voice_id,  # type: ignore[attr-defined]
                                            samplerate=self.mixer.samplerate)
            self.engine = ClipSpeechEngine(live, self.mixer, self.phrase_cache)  # type: ignore[arg-type]
        if self.mixer is not None and beeps:
            mixer = self.mixer
            self.beeper = ProximityBeeper(lambda samples, pan, vol: mixer.play(samples, "beep", pan, vol),
                                          samplerate=mixer.samplerate)
        self.alerts = AlertManager(self.engine, on_event=self._log)
        self.announcer = Announcer(self.alerts)

        # 2. Input modules
        self.camera: CameraStream = create_camera(camera_source, on_status=self._on_status)
        self.sensor = create_sensor(
            sensor,
            on_distance=self._on_distance,
            on_status=self._on_status,
            on_command=self._on_command,
        )
        try:
            self.detector, self.detector_name = load_detector(detector, detector_options)
        except Exception as exc:  # noqa: BLE001 - a bad --detector spec must not stop the app
            self.detector, self.detector_name = None, f"failed: {exc}"
        # Optional AI add-ons (hazard model, depth): load in the background, never block startup
        self.ai = AIPipeline(hazards=hazards, depth=depth, on_log=self._log)
        self.ocr = OCRService(self._on_ocr_result, languages=languages, reader=ocr_reader) if ocr_enabled else None
        self._detection_thread = threading.Thread(target=self._detection_loop, name="detection", daemon=True)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "SmartSpectaclesApp":
        if self.phrase_cache is not None:
            # Render (first run only, ~1 s) and load the fixed phrases in the background;
            # until a clip is ready, its sentence is spoken live.
            phrases = [(text, TTS_URGENT_RATE if prio == Priority.CRITICAL else TTS_RATE)
                       for text, prio in self.announcer.phrase_vocabulary()]
            self.phrase_cache.warm_in_background(
                phrases, on_done=lambda n: self._log({"event": "phrase_cache_ready", "clips": n})
            )
        if self.beeper is not None:
            self.beeper.start()
        self.alerts.start()
        self._log({"event": "startup", "detector": self.detector_name,
                   "sensor": type(self.sensor).__name__ if self.sensor else None,
                   "tts": self.engine.name})
        if self.mixer is not None:
            print(f"[APP] audio: {self.mixer.host_api}, {self.mixer.samplerate} Hz, {self.mixer.latency_ms} ms output latency")
        print(f"[APP] TTS={self.engine.name}  detector={self.detector_name}  "
              f"sensor={type(self.sensor).__name__ if self.sensor else 'none'}  camera={self.camera.source}")
        self.camera.start()
        if self.sensor is not None:
            self.sensor.start()
        self.ai.start()
        if self.detector is None:
            self.announcer.announce_status("detector_unavailable")
        else:
            self._detection_thread.start()
        if self.ocr is not None:
            self.ocr.warm_up()
        self.announcer.announce_status("system_ready")
        return self

    def run(self, duration: Optional[float] = None) -> None:
        """Main thread: display and keyboard handling until quit, Ctrl+C or ``duration``."""
        if not self.display and sys.stdin is not None and sys.stdin.isatty():
            threading.Thread(target=self._console_input, name="console", daemon=True).start()
        deadline = None if duration is None else time.monotonic() + duration
        try:
            while not self._stop.is_set():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                self._tick()
                if self.display:
                    self._show_frame()
                else:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def stop(self) -> None:
        self._stop.set()

    def shutdown(self) -> None:
        if getattr(self, "_shut_down", False):
            return
        self._shut_down = True
        self._stop.set()
        # Stop inputs first so no new alerts arrive after the goodbye message
        if self._detection_thread.is_alive():
            self._detection_thread.join(timeout=3.0)
        if self.sensor is not None:
            self.sensor.stop()
        self.camera.stop()
        if self.beeper is not None:
            self.beeper.stop()
        self.alerts.clear()
        self.announcer.announce_status("system_stopping")
        self.alerts.stop(drain_timeout=3.0)
        self.engine.close()
        if self.mixer is not None:
            self.mixer.close()
        if self.display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:  # headless OpenCV build: no windows to close
                pass
        self._log({"event": "shutdown", **self.summary()})
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    # ------------------------------------------------------------------ callbacks
    def _on_status(self, event: str) -> None:
        self.announcer.announce_status(event)

    def _on_distance(self, readings: dict, timestamp: float) -> None:
        if self.beeper is not None:
            self.beeper.update(readings, timestamp)  # instant cue first
        self.announcer.announce_distance(readings, source_time=timestamp)

    def _on_command(self, command: str) -> None:
        if command == "ocr":
            self.request_ocr()

    def request_ocr(self, large_board: bool = False, quiet: bool = False) -> bool:
        """Read text in front of the user (key 'r' / space, 'l' for a large board, or hardware button).

        Uses a high-resolution still from the ESP32-CAM (/capture) when available, else
        the sharpest recent stream frame. ``quiet`` (auto-OCR) skips the "Reading text" cue.
        """
        if self.ocr is None or self.ocr.available is False:
            if not quiet:
                self.announcer.announce_status("ocr_unavailable")
            return False
        if self.ocr.busy:
            return False
        frames = self.camera.get_burst()
        if not frames:
            if not quiet:
                self.announcer.announce_status("camera_disconnected")
            return False
        if not quiet:
            self.announcer.announce_status("ocr_started")
        return self.ocr.request(frames, still=self.camera.capture_still, large_board=large_board)

    # ------------------------------------------------------------------ user commands
    def set_mode(self, mode: str) -> None:
        """'camera' pauses object detection (sensor warnings continue), 'detect' resumes it."""
        if mode in MODE_NAMES and mode != self.mode:
            self.mode = mode
            if mode == "camera":
                self.last_detections = []
            self._log({"event": "mode", "mode": mode})
            print(f"[APP] mode: {MODE_NAMES[mode]}")

    def toggle_voice(self) -> bool:
        """Voice off = only CRITICAL warnings (and requested text) are spoken; beeps stay on."""
        self.voice_enabled = not self.voice_enabled
        if self.voice_enabled:
            self.alerts.min_priority = None
        else:
            self.alerts.min_priority = Priority.CRITICAL
            self.alerts.clear(below=Priority.CRITICAL)
        print(f"[APP] voice: {'on' if self.voice_enabled else 'off (critical only)'}")
        return self.voice_enabled

    def toggle_auto_ocr(self) -> bool:
        self.auto_ocr = not self.auto_ocr
        self._last_auto_ocr = time.monotonic()
        print(f"[APP] auto text reading: {'on' if self.auto_ocr else 'off'}")
        return self.auto_ocr

    def handle_key(self, key: str) -> None:
        """Shared by the preview window and the console."""
        if key in ("q", "\x1b"):
            self.stop()
        elif key == "1":
            self.set_mode("camera")
        elif key == "2":
            self.set_mode("detect")
        elif key in (" ", "3", "r"):
            self.request_ocr()
        elif key == "l":
            self.request_ocr(large_board=True)
        elif key == "a":
            self.toggle_auto_ocr()
        elif key == "v":
            self.toggle_voice()

    def _tick(self) -> None:
        """Periodic work on the main thread."""
        if self.auto_ocr and time.monotonic() - self._last_auto_ocr >= AUTO_OCR_INTERVAL_SEC:
            self._last_auto_ocr = time.monotonic()
            self.request_ocr(quiet=True)

    def _on_ocr_result(self, result: dict[str, Any]) -> None:
        self._log({"event": "ocr_result", **result})
        if result.get("text"):
            self.last_ocr_text = str(result["text"])
        if result.get("error") and self.ocr is not None and self.ocr.available is False:
            self.errors.append(f"OCR: {result['error']}")
            self.announcer.announce_status("ocr_unavailable")
        else:
            self.announcer.announce_text(result)

    # ------------------------------------------------------------------ detection loop
    def _detection_loop(self) -> None:
        last_id = -1
        while not self._stop.is_set():
            t0 = time.monotonic()
            frame, frame_id, frame_time = self.camera.get_latest_timed()
            if self.mode != "detect":
                self._stop.wait(0.05)
                continue
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                try:
                    detections = self.detector.detect(frame)
                    distance = self.sensor.get_distance("front") if self.sensor is not None else None
                    detections = self.ai.augment(frame, detections, front_cm=distance)
                    self._detection_ms.append((time.monotonic() - t0) * 1000.0)
                    self._detection_failures = 0
                    self.detection_runs += 1
                    self._detection_times.append(time.monotonic())
                    del self._detection_times[:-30]
                    self.last_detections = detections
                    h, w = frame.shape[:2]
                    self.announcer.announce_objects(detections, w, h, distance_cm=distance, source_time=frame_time)
                except Exception as exc:  # noqa: BLE001
                    self._detection_failures += 1
                    self.errors.append(f"detector: {exc!r}")
                    if self._detection_failures >= MAX_DETECTOR_FAILURES:
                        self.announcer.announce_status("detector_unavailable")
                        self._log({"event": "detector_disabled", "error": repr(exc)})
                        return
            # Interval 0 = event-driven: poll for the next frame every 5 ms
            self._stop.wait(max(0.005, DETECTION_INTERVAL_SEC - (time.monotonic() - t0)))

    # ------------------------------------------------------------------ UI
    @property
    def detection_fps(self) -> float:
        t = self._detection_times
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 2 and t[-1] > t[0] else 0.0

    def render_hud(self, frame: Optional[np.ndarray]) -> np.ndarray:
        """Camera frame with boxes, track IDs, mode, FPS, distances and the last text read."""
        if frame is None:
            canvas = np.zeros((240, 480, 3), dtype=np.uint8)
            cv2.putText(canvas, "Waiting for camera...", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        else:
            canvas = frame.copy()
            if canvas.shape[1] < 480:  # QVGA from the ESP32: enlarge so the text stays readable
                scale = 480 / canvas.shape[1]
                canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            else:
                scale = 1.0
            for det in self.last_detections:
                if det.get("bbox") is None:
                    continue
                x1, y1, x2, y2 = (int(v * scale) for v in det["bbox"])
                if det.get("approaching"):
                    color = (0, 0, 255)
                elif det.get("hazard"):
                    color = (0, 140, 255)  # orange: hazard model
                else:
                    color = (0, 220, 0)
                label = det["label"]
                if det.get("track_id") is not None:
                    label += f" #{det['track_id']}"
                label += f" {det['confidence']:.2f}"
                if det.get("distance_m") is not None:
                    label += f" {det['distance_m']:.1f}m"
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                cv2.putText(canvas, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        h, w = canvas.shape[:2]
        top = f"{MODE_NAMES[self.mode]}"
        if self.mode == "detect":
            top += f"  {self.detection_fps:.1f} FPS"
        top += f"  voice:{'on' if self.voice_enabled else 'off'}"
        if self.auto_ocr:
            top += "  auto-OCR"
        cv2.rectangle(canvas, (0, 0), (w, 26), (0, 0, 0), -1)
        cv2.putText(canvas, top, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        readings = self.sensor.get_distances() if self.sensor is not None else {}
        status = "  ".join(
            f"{d[0].upper()}:{readings[d]:.0f}cm" if readings.get(d) is not None else f"{d[0].upper()}:--"
            for d in ("left", "front", "right")
        )
        if self.ocr is not None and self.ocr.busy:
            status += "  | reading text..."
        if self.last_ocr_text:
            text = self.last_ocr_text if len(self.last_ocr_text) <= 48 else self.last_ocr_text[:45] + "..."
            cv2.rectangle(canvas, (0, h - 56), (w, h - 30), (0, 0, 0), -1)
            cv2.putText(canvas, f"Text: {text}", (8, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(canvas, status, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        return canvas

    def _show_frame(self) -> None:
        frame, _ = self.camera.get_latest()
        cv2.imshow("Smart Spectacles (1 cam, 2 detect, space read, l board, a auto, v voice, q quit)",
                   self.render_hud(frame))
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            self.stop()
        elif key != 255:
            self.handle_key(chr(key).lower())

    def _console_input(self) -> None:
        print("[APP] Commands + Enter: 1 camera, 2 detect, r read text, l large board, "
              "a auto-read, v voice, q quit.")
        for line in sys.stdin:
            cmd = line.strip().lower() or " "
            self.handle_key(cmd[0])
            if self._stop.is_set():
                return

    # ------------------------------------------------------------------ logging & stats
    def _log(self, record: dict[str, Any]) -> None:
        if self._log_file is None:
            return
        record.setdefault("time", time.time())
        with self._log_lock:
            if self._log_file is not None:
                self._log_file.write(json.dumps(record, default=str) + "\n")
                self._log_file.flush()

    def summary(self) -> dict[str, Any]:
        waits = [w for _, w in self.alerts.latencies]
        by_priority: dict[str, list[float]] = {}
        for alert, wait in self.alerts.latencies:
            by_priority.setdefault(alert.priority.name, []).append(wait)
        e2e: dict[str, list[float]] = {}
        for alert, sec in self.alerts.end_to_end:
            e2e.setdefault(alert.category, []).append(sec)
        det_ms = sorted(self._detection_ms)

        def pct(values: list[float], q: float) -> Optional[float]:
            return round(sorted(values)[min(len(values) - 1, int(q * len(values)))], 3) if values else None

        return {
            "runtime_sec": round(time.monotonic() - self.started_at, 1),
            "tts": self.engine.name,
            "detector": self.detector_name,
            "detection_runs": self.detection_runs,
            "detection_fps": round(self.detection_fps, 1),
            "ai": self.ai.summary(),
            "camera_frames": self.camera.frames_read,
            "sensor_readings": getattr(self.sensor, "readings", 0),
            "alerts": dict(self.alerts.stats),
            "queue_wait_sec": {
                "max": round(max(waits), 3) if waits else None,
                "mean": round(sum(waits) / len(waits), 3) if waits else None,
                "by_priority_max": {k: round(max(v), 3) for k, v in by_priority.items()},
            },
            # capture (camera frame / sensor reading) -> speech starts, seconds
            "end_to_end_sec": {k: {"median": pct(v, 0.5), "p95": pct(v, 0.95), "n": len(v)} for k, v in e2e.items()},
            "detection_ms": {"median": pct(det_ms, 0.5), "p95": pct(det_ms, 0.95)} if det_ms else None,
            "beeps": self.beeper.beeps if self.beeper is not None else 0,
            "clips": {"loaded": len(self.phrase_cache), "played": getattr(self.engine, "clip_hits", 0),
                      "live_fallbacks": getattr(self.engine, "live_fallbacks", 0)} if self.phrase_cache else None,
            "errors": self.errors[-10:],
        }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI Smart Spectacles: integrated voice assistant")
    p.add_argument("--camera", default="auto",
                   help="'auto' (find the ESP32-CAM, else webcam 0), ESP32-CAM URL, webcam index, video file, or 'sim'")
    p.add_argument("--sensor", default=SERIAL_PORT,
                   help="serial port (COM3, /dev/ttyUSB0), http:// URL of the ESP32 distance endpoint, 'sim' or 'none'")
    p.add_argument("--detector", default="auto",
                   help="'auto', 'yolo', 'sim', 'none', or Member 2's 'package.module:ClassName'")
    p.add_argument("--hazards", default="auto",
                   help="hazard model (stairs, potholes, ...): 'auto', 'none' or a weights path")
    p.add_argument("--depth", default="auto",
                   help="AI distance estimation: 'auto', 'none' or a Hugging Face model id")
    p.add_argument("--conf", type=float, default=None, help="detector confidence threshold (Member 2's ObjectDetector)")
    p.add_argument("--imgsz", type=int, default=None, help="detector input size, e.g. 320 or 416")
    p.add_argument("--tts", default="auto", choices=["auto", "pyttsx3", "console"])
    p.add_argument("--no-voice", action="store_true", help="speak only critical warnings (beeps stay on)")
    p.add_argument("--mode", default="detect", choices=list(MODE_NAMES), help="start mode")
    p.add_argument("--auto-ocr", action="store_true", help="read text automatically every 4 s")
    p.add_argument("--languages", nargs="+", default=None, help="OCR languages, e.g. en  or  kn en")
    p.add_argument("--no-ocr", action="store_true", help="disable text reading")
    p.add_argument("--no-display", action="store_true", help="run without the preview window")
    p.add_argument("--no-beeps", action="store_true", help="disable proximity beeps")
    p.add_argument("--no-clips", action="store_true", help="speak everything live (no pre-rendered phrases)")
    p.add_argument("--duration", type=float, default=None, help="stop after N seconds")
    p.add_argument("--log", default=None, help="append JSON-lines event log to this file")
    p.add_argument("--report", default=None, help="write the final JSON summary to this file")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    detector_options = {k: v for k, v in (("conf_threshold", args.conf), ("imgsz", args.imgsz)) if v is not None}
    app = SmartSpectaclesApp(
        camera_source=args.camera,
        sensor=args.sensor,
        detector=args.detector,
        detector_options=detector_options or None,
        tts=args.tts,
        display=not args.no_display,
        ocr_enabled=not args.no_ocr,
        languages=args.languages,
        log_path=args.log,
        beeps=not args.no_beeps,
        clips=not args.no_clips,
        hazards=args.hazards,
        depth=args.depth,
    )
    app.mode = args.mode
    if args.auto_ocr:
        app.toggle_auto_ocr()
    if args.no_voice:
        app.toggle_voice()
    app.start()
    app.run(duration=args.duration)
    summary = app.summary()
    print(json.dumps(summary, indent=2))
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
