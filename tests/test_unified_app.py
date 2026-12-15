"""Tests for the simple SmartSpectacles integration app (`integration/main.py`)."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import MODE_NAMES, SimpleSpectaclesApp, draw_simple_hud  # noqa: E402
from sensors.tof_sensor import DistanceReading  # noqa: E402


def test_simple_app_analyzes_image_for_detection_and_ocr() -> None:
    app = SimpleSpectaclesApp(languages=("en",), conf_threshold=0.35, imgsz=320, dry_run_voice=True)
    ocr_root = (
        PROJECT_ROOT / "Object-detection"
        if (PROJECT_ROOT / "Object-detection" / "tests").exists()
        else PROJECT_ROOT
    )
    sample = cv2.imread(
        str(ocr_root / "tests" / "sample_images" / "department_signboard.png")
    )
    assert sample is not None

    out = app.analyze_image(sample, large_board=False)
    assert isinstance(out["objects"], list)
    assert set(out["ocr"].keys()) == {"text", "confidence"}
    assert "computer science" in out["ocr"]["text"].lower()


def test_simple_app_alert_prioritization() -> None:
    app = SimpleSpectaclesApp(dry_run_voice=True)
    det_res = {
        "detections": [
            {
                "object": "person",
                "direction": "left",
                "proximity": "near",
                "approaching": True,
                "is_new_announcement": True,
            }
        ],
        "low_light": True,
    }
    tof = DistanceReading(front_cm=60.0, left_cm=120.0, right_cm=150.0)
    alerts = app.process_alerts(det_res, tof=tof)
    assert any("Stop! Obstacle front" in a for a in alerts)
    assert "person" in alerts
    assert "low_light" in alerts


def test_simple_hud_renders_all_modes() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    tof = DistanceReading(front_cm=75.0)
    for mode_name in MODE_NAMES.values():
        hud = draw_simple_hud(frame, mode_name=mode_name, fps=12.5, last_ocr="ROOM CS-204", tof=tof)
        assert hud.shape == frame.shape
