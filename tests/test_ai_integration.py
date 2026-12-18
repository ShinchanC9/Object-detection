"""Tests for the AI add-ons in the app: hazard detections, depth distances, calibration, failures.

Fake models stand in for hazard_detection.HazardDetector and depth.DepthEstimator, so no
weights or GPU are needed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from integration.ai_models import AIPipeline  # noqa: E402
from integration.main import SmartSpectaclesApp  # noqa: E402
from voice.alert_manager import AlertManager  # noqa: E402
from voice.announcer import Announcer, describe_estimated_distance, pluralize  # noqa: E402
from voice.tts_engine import ConsoleEngine  # noqa: E402

FRAME = np.zeros((240, 320, 3), np.uint8)


class FakeHazards:
    def detect(self, frame):
        return [{"label": "stairs", "confidence": 0.8, "bbox": [120, 120, 200, 230], "track_id": None, "hazard": True}]


class FakeDepth:
    """Depth map = 3 m everywhere; scale updated by calibrate()."""

    def __init__(self):
        self.scale = 1.0
        self.calls = []

    def estimate(self, frame):
        return np.full(frame.shape[:2], 3.0 * self.scale, np.float32)

    def object_distance(self, depth_map, bbox):
        x1, y1, x2, y2 = (int(v) for v in bbox)
        return float(np.median(depth_map[y1:y2, x1:x2]))

    def calibrate(self, measured_cm, depth_map):
        self.calls.append(measured_cm)
        self.scale = (measured_cm / 100.0) / float(np.median(depth_map)) * self.scale


def _pipeline(hazards=FakeHazards, depth=FakeDepth):
    return AIPipeline(hazards="auto" if hazards else "none", depth="auto" if depth else "none",
                      hazard_loader=lambda spec: hazards(), depth_loader=lambda spec: depth()).start(background=False)


def test_pipeline_adds_hazards_and_distances():
    ai = _pipeline()
    assert ai.status == {"hazards": "ready", "depth": "ready"}
    out = ai.augment(FRAME, [{"label": "person", "confidence": 0.9, "bbox": [0, 0, 100, 200], "track_id": 1}])
    assert [d["label"] for d in out] == ["person", "stairs"]
    assert out[1]["hazard"] is True
    assert all(d["distance_m"] == 3.0 for d in out)
    assert ai.summary()["depth_ms_median"] is not None


def test_depth_calibrates_from_front_sensor_only_in_range():
    ai = _pipeline(hazards=None)
    ai.augment(FRAME, [], front_cm=150)
    assert ai.depth_estimator.calls == [150] and ai.calibrations == 1
    out = ai.augment(FRAME, [{"label": "chair", "confidence": 0.9, "bbox": [10, 10, 50, 50]}], front_cm=8190)
    assert ai.calibrations == 1  # out-of-range reading is not used
    assert out[0]["distance_m"] == 1.5  # scaled by the 150 cm calibration


def test_missing_or_failing_models_disable_only_that_feature():
    def broken(spec):
        raise FileNotFoundError("no weights: run python -m hazard_detection.train")

    ai = AIPipeline(hazards="auto", depth="auto", hazard_loader=broken, depth_loader=lambda s: FakeDepth()).start(False)
    assert ai.status["hazards"].startswith("unavailable: FileNotFoundError")
    assert ai.status["depth"] == "ready"

    class Crashing(FakeDepth):
        def estimate(self, frame):
            raise RuntimeError("CUDA OOM")

    ai = AIPipeline(hazards="none", depth="auto", depth_loader=lambda s: Crashing()).start(False)
    dets = [{"label": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10]}]
    assert ai.augment(FRAME, dets) == dets  # frame still passes through
    assert ai.depth_estimator is None and ai.status["depth"].startswith("failed")


def test_disabled_pipeline_is_a_no_op():
    ai = AIPipeline(hazards="none", depth="none").start(background=False)
    dets = [{"label": "cup", "confidence": 0.9, "bbox": None}]
    assert ai.augment(FRAME, dets) == dets
    assert ai.status == {"hazards": "disabled", "depth": "disabled"}


def test_announcer_speaks_hazards_urgently_with_estimated_distance():
    engine = ConsoleEngine(printer=None)
    alerts = AlertManager(engine)
    ann = Announcer(alerts)
    queued = ann.announce_objects(
        [
            {"label": "stairs", "confidence": 0.8, "bbox": [120, 100, 200, 230], "hazard": True, "distance_m": 2.3},
            {"label": "chair", "confidence": 0.9, "bbox": [10, 100, 60, 200], "distance_m": 4.2},
            {"label": "person", "confidence": 0.9, "bbox": [250, 100, 300, 200], "distance_m": 0.6},
        ],
        320, 240,
    )
    texts = {a.text: a.priority.name for a in queued}
    assert texts["Stairs ahead, about 2.5 metres."] == "HIGH"  # hazard model -> urgent
    scene = [t for t in texts if t.startswith(("Chair", "Person"))]
    assert scene and "Person very close on your right, less than 1 metre." in scene[0]
    assert "Chair on your left, about 4 metres." in scene[0]


def test_sensor_distance_wins_over_estimate_ahead_and_far_estimates_are_skipped():
    alerts = AlertManager(ConsoleEngine(printer=None))
    ann = Announcer(alerts)
    queued = ann.announce_objects(
        [{"label": "door", "confidence": 0.9, "bbox": [130, 50, 190, 200], "distance_m": 2.0},
         {"label": "tree", "confidence": 0.9, "bbox": [0, 50, 40, 200], "distance_m": 12.0}],
        320, 240, distance_cm=110,
    )
    text = queued[0].text
    assert "Door ahead, 1.1 metres." in text
    assert "Tree on your left." in text  # 12 m estimate is too uncertain to speak


def test_estimated_distance_words_and_plurals():
    assert describe_estimated_distance(0.4) == "less than 1 metre"
    assert describe_estimated_distance(1.1) == "about 1 metre"
    assert describe_estimated_distance(2.74) == "about 2.5 metres"
    assert describe_estimated_distance(3.0) == "about 3 metres"
    assert pluralize("stairs", 2) == "stairs" and pluralize("scissors", 3) == "scissors"
    assert pluralize("person", 2) == "people"


def test_app_runs_with_ai_addons():
    engine = ConsoleEngine(rate=400, simulate_duration=False, printer=None)
    app = SmartSpectaclesApp(camera_source="sim", sensor="sim", detector="sim", engine=engine,
                             display=False, ocr_enabled=False, beeps=False, clips=False)
    app.ai = _pipeline()
    app.start()
    try:
        end = time.monotonic() + 5
        while time.monotonic() < end and not any(d.get("hazard") for d in app.last_detections):
            time.sleep(0.05)
        assert any(d.get("hazard") for d in app.last_detections)
        assert all("distance_m" in d for d in app.last_detections if d.get("bbox") is not None)
        hud = app.render_hud(FRAME)
        assert hud.shape[1] == 480
    finally:
        app.shutdown()
    assert app.summary()["ai"]["status"] == {"hazards": "ready", "depth": "ready"}
    assert any("Stairs" in s for s in engine.spoken)
