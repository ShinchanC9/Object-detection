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

    # Real hardware: ESP32-CAM stream + sensor on COM3, auto-detect Member 2's detector
    python -m integration.main --camera http://192.168.4.1:81/stream --sensor COM3

    # Laptop webcam, no sensor, headless, stop after 60 s and save a JSON report
    python -m integration.main --camera 0 --sensor none --no-display --duration 60 --report reports/run.json

Keys (display window or console): r = read text, q = quit.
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

from config import CAMERA_STREAM_URL, DETECTION_INTERVAL_SEC, SERIAL_PORT  # noqa: E402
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


class SmartSpectaclesApp:
    def __init__(
        self,
        camera_source: str = CAMERA_STREAM_URL,
        sensor: str = SERIAL_PORT,
        detector: str = "auto",
        tts: str = "auto",
        engine: Optional[SpeechEngine] = None,
        display: bool = True,
        ocr_enabled: bool = True,
        languages: Optional[list[str]] = None,
        log_path: Optional[str] = None,
        ocr_reader: Any = None,
        beeps: bool = True,
        clips: bool = True,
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
            self.detector, self.detector_name = load_detector(detector)
        except Exception as exc:  # noqa: BLE001 - a bad --detector spec must not stop the app
            self.detector, self.detector_name = None, f"failed: {exc}"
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
            cv2.destroyAllWindows()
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

    def request_ocr(self) -> bool:
        """Read text in front of the user (key 'r' or hardware button)."""
        if self.ocr is None or self.ocr.available is False:
            self.announcer.announce_status("ocr_unavailable")
            return False
        if self.ocr.busy:
            return False
        frames = self.camera.get_burst()
        if not frames:
            self.announcer.announce_status("camera_disconnected")
            return False
        self.announcer.announce_status("ocr_started")
        return self.ocr.request(frames)

    def _on_ocr_result(self, result: dict[str, Any]) -> None:
        self._log({"event": "ocr_result", **result})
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
            if frame is not None and frame_id != last_id:
                last_id = frame_id
                try:
                    detections = self.detector.detect(frame)
                    self._detection_ms.append((time.monotonic() - t0) * 1000.0)
                    self._detection_failures = 0
                    self.detection_runs += 1
                    self.last_detections = detections
                    h, w = frame.shape[:2]
                    distance = self.sensor.get_distance("front") if self.sensor is not None else None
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
    def _show_frame(self) -> None:
        frame, _ = self.camera.get_latest()
        if frame is None:
            canvas = np.zeros((240, 480, 3), dtype=np.uint8)
            cv2.putText(canvas, "Waiting for camera...", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        else:
            canvas = frame.copy()
            for det in self.last_detections:
                if det.get("bbox") is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in det["bbox"])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(canvas, f"{det['label']} {det['confidence']:.2f}", (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
        readings = self.sensor.get_distances() if self.sensor is not None else {}
        status = "  ".join(
            f"{d[0].upper()}:{readings[d]:.0f}cm" if readings.get(d) is not None else f"{d[0].upper()}:--"
            for d in ("left", "front", "right")
        )
        if self.ocr is not None and self.ocr.busy:
            status += "  | reading text..."
        cv2.putText(canvas, status, (10, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("Smart Spectacles (r = read text, q = quit)", canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            self.stop()
        elif key == ord("r"):
            self.request_ocr()

    def _console_input(self) -> None:
        print("[APP] Type 'r' + Enter to read text, 'q' + Enter to quit.")
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd == "q":
                self.stop()
                return
            if cmd == "r":
                self.request_ocr()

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
    p.add_argument("--camera", default=CAMERA_STREAM_URL,
                   help="ESP32-CAM URL, webcam index (0), video file, or 'sim'")
    p.add_argument("--sensor", default=SERIAL_PORT, help="serial port (COM3, /dev/ttyUSB0), 'sim' or 'none'")
    p.add_argument("--detector", default="auto",
                   help="'auto', 'yolo', 'sim', 'none', or Member 2's 'package.module:ClassName'")
    p.add_argument("--tts", default="auto", choices=["auto", "pyttsx3", "console"])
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
    app = SmartSpectaclesApp(
        camera_source=args.camera,
        sensor=args.sensor,
        detector=args.detector,
        tts=args.tts,
        display=not args.no_display,
        ocr_enabled=not args.no_ocr,
        languages=args.languages,
        log_path=args.log,
        beeps=not args.no_beeps,
        clips=not args.no_clips,
    )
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
