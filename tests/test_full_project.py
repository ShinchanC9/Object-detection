"""Tests for the full-project integration: app modes/keys, voice mute, OCR stills and large boards,
Member 2's detect_detailed adapter, the HTTP distance sensor and the HUD."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from integration.detector import DetectorAdapter  # noqa: E402
from integration.distance_sensor import HttpDistanceSensor, create_sensor  # noqa: E402
from integration.main import SmartSpectaclesApp  # noqa: E402
from voice.alert_manager import AlertManager, Priority  # noqa: E402
from voice.tts_engine import ConsoleEngine  # noqa: E402


class BoardReader:
    """Member 3 TextReader stand-in that records which entry point was used."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def select_suitable_frame(self, frames):
        return frames[-1], None

    def read_text(self, frame, preprocess_mode="auto"):
        self.calls.append(("read_text", frame.shape))
        return {"text": "EXIT", "confidence": 0.9}

    def read_large_board(self, frame, grid=(2, 2), preprocess_mode="clahe"):
        self.calls.append(("read_large_board", frame.shape))
        return {"text": "PLATFORM 2 TRAINS TO MYSURU", "confidence": 0.88}


def _app(**kwargs):
    engine = ConsoleEngine(rate=400, simulate_duration=False, printer=None)
    reader = BoardReader()
    app = SmartSpectaclesApp(camera_source="sim", sensor="none", detector="sim", engine=engine,
                             display=False, ocr_reader=reader, beeps=False, clips=False, **kwargs)
    return app, engine, reader


def _wait(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_keys_switch_modes_and_pause_detection():
    app, _, _ = _app()
    app.start()
    try:
        assert _wait(lambda: app.detection_runs > 2)
        app.handle_key("1")
        assert app.mode == "camera" and app.last_detections == []
        time.sleep(0.2)
        runs = app.detection_runs
        time.sleep(0.4)
        assert app.detection_runs == runs  # paused
        app.handle_key("2")
        assert _wait(lambda: app.detection_runs > runs)
        app.handle_key("q")
        assert app._stop.is_set()
    finally:
        app.shutdown()


def test_ocr_uses_hires_still_and_large_board():
    app, engine, reader = _app()
    still = np.zeros((1200, 1600, 3), np.uint8)
    app.camera.capture_still = lambda *a, **k: still
    app.start()
    try:
        assert _wait(lambda: app.camera.get_burst())
        app.handle_key("l")
        assert _wait(lambda: "PLATFORM 2 TRAINS TO MYSURU" in " ".join(engine.spoken))
        assert reader.calls[0] == ("read_large_board", still.shape)  # hi-res still, not the stream frame
        assert app.last_ocr_text == "PLATFORM 2 TRAINS TO MYSURU"
        assert _wait(lambda: not app.ocr.busy)
        app.handle_key(" ")
        assert _wait(lambda: any("EXIT" in s for s in engine.spoken))
        assert reader.calls[-1][0] == "read_text"
    finally:
        app.shutdown()


def test_ocr_falls_back_to_stream_frame_without_still():
    app, engine, reader = _app()
    app.camera.capture_still = lambda *a, **k: None
    app.start()
    try:
        assert _wait(lambda: app.camera.get_burst())
        assert app.request_ocr() is True
        assert _wait(lambda: reader.calls)
        assert reader.calls[0][1] == app.camera.get_burst()[-1].shape
    finally:
        app.shutdown()


def test_auto_ocr_reads_periodically_without_cue(monkeypatch):
    import integration.main as main_mod

    monkeypatch.setattr(main_mod, "AUTO_OCR_INTERVAL_SEC", 0.3)
    app, engine, reader = _app()
    app.start()
    try:
        app.handle_key("a")
        assert app.auto_ocr
        app.run(duration=1.5)
    finally:
        app.shutdown()
    assert len([c for c in reader.calls if c[0] == "read_text"]) >= 2
    assert "Reading text." not in engine.spoken


def test_voice_toggle_keeps_only_critical():
    engine = ConsoleEngine(printer=None)
    alerts = AlertManager(engine)
    alerts.min_priority = Priority.CRITICAL
    assert alerts.submit("Person ahead", Priority.HIGH, category="object") is None
    assert alerts.submit("Stop. Obstacle, 30 centimetres.", Priority.CRITICAL, category="obstacle") is not None
    assert alerts.submit("Text reads: EXIT", Priority.NORMAL, category="text") is not None  # requested
    assert alerts.stats["muted"] == 1

    app, _, _ = _app()
    assert app.toggle_voice() is False and app.alerts.min_priority == Priority.CRITICAL
    assert app.toggle_voice() is True and app.alerts.min_priority is None
    app.shutdown()


def test_detect_detailed_adapter_keeps_direction_and_approaching():
    def detect_detailed(frame):
        return {"latency_ms": 12.0, "fps": 30.0, "detections": [
            {"object": "person", "confidence": 0.9, "track_id": 4, "bbox": [10, 10, 100, 200],
             "direction": "ahead", "proximity": "near", "approaching": True},
        ]}

    adapter = DetectorAdapter("member2.detect_detailed", detect_detailed, detailed=True)
    dets = adapter.detect(np.zeros((240, 320, 3), np.uint8))
    assert dets[0]["label"] == "person" and dets[0]["track_id"] == 4
    assert dets[0]["approaching"] is True and dets[0]["direction"] == "ahead"
    assert adapter.last_info["latency_ms"] == 12.0


def test_hud_renders_detections_and_ocr_text():
    app, _, _ = _app()
    app.last_detections = [{"label": "person", "confidence": 0.9, "bbox": [10, 10, 100, 200],
                            "track_id": 3, "approaching": True}]
    app.last_ocr_text = "A very long sign text that should be shortened on the screen display"
    out = app.render_hud(np.zeros((240, 320, 3), np.uint8))
    assert out.shape[1] == 480  # QVGA enlarged
    assert out.any()
    assert app.render_hud(None).shape == (240, 480, 3)
    app.shutdown()


class _DistanceHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = json.dumps({"front_distance": 45, "left_distance": 8190, "right_distance": 120}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_http_distance_sensor():
    server = HTTPServer(("127.0.0.1", 0), _DistanceHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    got = []
    url = f"http://127.0.0.1:{server.server_port}/distance"
    sensor = create_sensor(url, on_distance=lambda r, t: got.append(r))
    assert isinstance(sensor, HttpDistanceSensor)
    sensor.start()
    try:
        assert _wait(lambda: got)
        assert got[0] == {"front": 45.0, "left": None, "right": 120.0}
        assert sensor.get_distance("front") == 45.0
    finally:
        sensor.stop()
        server.shutdown()


class _ProcessFrameDetector:
    """Shape of Member 2's computer_vision.detector.ObjectDetector (no YOLO needed)."""

    def __init__(self, model_path="yolov8n.pt", confidence=0.35, image_size=640, device="auto"):
        self.confidence, self.image_size = confidence, image_size

    def process_frame(self, frame):
        data = {"device": "0", "inference_ms": 9.5, "objects": [
            {"class_id": 0, "class_name": "person", "confidence": 0.91,
             "bbox_xyxy": [100.0, 50.0, 250.0, 420.0], "track_id": 1, "is_new": True}]}
        return data, frame


def test_computer_vision_process_frame_detector(monkeypatch):
    import types
    from integration.detector import load_detector

    module = types.ModuleType("fake_cv_detector")
    module.ObjectDetector = _ProcessFrameDetector
    monkeypatch.setitem(sys.modules, "fake_cv_detector", module)

    det, name = load_detector("fake_cv_detector:ObjectDetector", {"conf_threshold": 0.5, "imgsz": 320})
    assert name.endswith(".process_frame")
    assert det._fn.__self__.confidence == 0.5 and det._fn.__self__.image_size == 320  # options renamed
    out = det.detect(np.zeros((480, 640, 3), np.uint8))
    assert out == [{"label": "person", "confidence": 0.91, "bbox": [100.0, 50.0, 250.0, 420.0], "track_id": 1}]
    assert det.last_info["inference_ms"] == 9.5
