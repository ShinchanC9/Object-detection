"""Tests for Member 4 integration: sensor parsing, detector adapter and the full simulated system."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from integration.detector import load_detector, normalize_detection  # noqa: E402
from integration.distance_sensor import parse_line  # noqa: E402
from integration.main import SmartSpectaclesApp  # noqa: E402
from voice.tts_engine import ConsoleEngine  # noqa: E402


@pytest.mark.parametrize(
    "line, expected",
    [
        ("85", ("distance", {"front": 85.0})),
        ("85.4\r\n", ("distance", {"front": 85.4})),
        ("D:120", ("distance", {"front": 120.0})),
        ("distance=42 cm", ("distance", {"front": 42.0})),
        ("850 mm", ("distance", {"front": 85.0})),
        ("1.5 m", ("distance", {"front": 150.0})),
        ('{"distance_cm": 63}', ("distance", {"front": 63.0})),
        ('{"distance": 63.5}', ("distance", {"front": 63.5})),
        ("OCR", ("command", "ocr")),
        ("BTN:OCR", ("command", "ocr")),
        ('{"cmd": "read"}', ("command", "ocr")),
        # team spec format (Member 1, VL53L0X x3); 8190 = out of range = clear
        ('{"front_distance": 65, "left_distance": 110, "right_distance": 8190}',
         ("distance", {"front": 65.0, "left": 110.0, "right": None})),
        ("F:65,L:40,R:90", ("distance", {"front": 65.0, "left": 40.0, "right": 90.0})),
        ("8190 mm", ("distance", {"front": None})),
        ('{"front_distance": 0, "left_distance": 50}', ("distance", {"left": 50.0})),  # 0 = sensor error
        ("0", ("invalid", None)),  # sensor error
        ("-1", ("invalid", None)),
        ("hello", ("invalid", None)),
        # firmware log lines must never become distances (false "Stop" at every ESP32 reset)
        ("=== AI Smart Spectacles: Member 1 (ESP32 + GC2145) ===", ("invalid", None)),
        ("[READY] Stream URL  : http://192.168.4.1:81/stream", ("invalid", None)),
        ("[CAM] PSRAM detected: YES (Free PSRAM: 4192123 bytes)", ("invalid", None)),
        ("[CAM] Detected sensor PID: 0x2145", ("invalid", None)),
        ("[WIFI] SoftAP started: SSID=SmartSpectacles-CAM, IP=192.168.4.1", ("invalid", None)),
        ("F:65 L:40", ("distance", {"front": 65.0, "left": 40.0})),
        ("range: 120 cm", ("distance", {"front": 120.0})),
        ("{broken", ("invalid", None)),
        ("", ("invalid", None)),
    ],
)
def test_parse_serial_line(line, expected):
    assert parse_line(line) == expected


def test_normalize_detection_formats():
    agreed = {"label": "person", "confidence": 0.9, "bbox": [1, 2, 3, 4]}
    assert normalize_detection(agreed) == {"label": "person", "confidence": 0.9, "bbox": [1.0, 2.0, 3.0, 4.0],
                                           "track_id": None}
    # team spec format from Member 2 (YOLOv8n + ByteTrack): no bbox
    spec = {"object": "person", "confidence": 0.91, "track_id": 1}
    assert normalize_detection(spec) == {"label": "person", "confidence": 0.91, "bbox": None, "track_id": 1}
    assert normalize_detection({"name": "chair", "conf": 0.7, "xyxy": np.array([[1, 2, 3, 4]])})["label"] == "chair"
    assert normalize_detection({"class": "door", "score": 0.6, "x": 10, "y": 20, "w": 5, "h": 5})["bbox"] == [10, 20, 15, 25]
    assert normalize_detection(("cup", 0.5, (1, 2, 3, 4)))["label"] == "cup"
    assert normalize_detection({"label": "x"})["bbox"] is None  # bbox is optional now
    assert normalize_detection({"confidence": 0.9}) is None  # but a label is required
    assert normalize_detection("garbage") is None


def test_load_detector_modes():
    assert load_detector("none")[0] is None
    sim, name = load_detector("sim")
    assert name == "simulated" and isinstance(sim.detect(np.zeros((480, 640, 3), np.uint8)), list)


class FakeOCRReader:
    """Stands in for Member 3's TextReader (same interface, no EasyOCR needed)."""

    def select_suitable_frame(self, frames):
        return frames[-1], None

    def read_text(self, frame, preprocess_mode="auto"):
        self.modes = getattr(self, "modes", []) + [preprocess_mode]
        time.sleep(0.2)
        return {"text": "COMPUTER SCIENCE DEPARTMENT", "confidence": 0.94}


class FailingDetector:
    name = "failing"

    def detect(self, frame):
        raise RuntimeError("model crashed")


def _make_app(tmp_path, **kwargs):
    engine = ConsoleEngine(rate=400, simulate_duration=True, printer=None)
    app = SmartSpectaclesApp(
        camera_source="sim",
        sensor="sim",
        detector="sim",
        engine=engine,
        display=False,
        ocr_reader=FakeOCRReader(),
        log_path=str(tmp_path / "events.jsonl"),
        **kwargs,
    )
    return app, engine


def test_full_simulated_system(tmp_path):
    app, engine = _make_app(tmp_path)
    app.sensor.period_sec = 4.0  # walk to the wall and back quickly
    app.start()
    time.sleep(1.5)
    assert app.request_ocr() is True
    app.run(duration=4.0)  # also performs shutdown

    summary = app.summary()
    spoken = engine.spoken
    assert any(s.startswith("Stop. Obstacle") for s in spoken), spoken
    assert "COMPUTER SCIENCE DEPARTMENT" in spoken
    announced = spoken + engine.interrupted
    assert "Obstacle on your left, 40 centimetres." in announced  # side sensor
    assert app.ocr._reader.modes == ["clahe"]  # single fast OCR pass when it finds text
    events = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    # LOW status messages are queued, but only spoken when nothing more important is waiting
    # (in this busy 5 s walk they may never get a turn, which is intended)
    queued = {e["text"] for e in events if e["event"] == "queued"}
    assert {"Camera connected.", "Distance sensor connected."} <= queued
    assert spoken[-1] == "Shutting down."
    assert summary["detection_runs"] > 3 and summary["camera_frames"] > 10
    assert summary["errors"] == []
    # urgent alerts must be spoken almost immediately
    assert summary["queue_wait_sec"]["by_priority_max"]["CRITICAL"] < 0.5
    # repeated announcements were suppressed rather than spoken
    assert summary["alerts"]["suppressed_duplicate"] > 0
    # end-to-end latency (sensor reading -> speech start) is tracked
    assert summary["end_to_end_sec"]["obstacle"]["median"] < 0.5
    assert events[0]["event"] == "startup" and events[-1]["event"] == "shutdown"


def test_detector_failure_is_announced_and_app_keeps_running(tmp_path):
    app, engine = _make_app(tmp_path)
    app.detector, app.detector_name = FailingDetector(), "failing"
    app.start()
    app.run(duration=4.0)
    assert "Object detection is not available." in engine.spoken
    assert any(s.startswith(("Stop. Obstacle", "Obstacle ahead")) for s in engine.spoken)  # sensor still works
    assert len([e for e in app.errors if "model crashed" in e]) == 5


def test_missing_serial_port_is_reported(tmp_path):
    engine = ConsoleEngine(printer=None)
    app = SmartSpectaclesApp(camera_source="sim", sensor="COM_DOES_NOT_EXIST", detector="none",
                             engine=engine, display=False, ocr_enabled=False)
    app.start()
    app.run(duration=1.5)
    assert "Distance sensor not responding. Walk carefully." in engine.spoken
    assert "Object detection is not available." in engine.spoken


def test_unreachable_camera_is_reported(tmp_path):
    engine = ConsoleEngine(printer=None)
    app = SmartSpectaclesApp(camera_source="does_not_exist.mp4", sensor="none", detector="none",
                             engine=engine, display=False, ocr_enabled=False)
    app.start()
    app.run(duration=1.5)
    assert "Camera disconnected." in engine.spoken
