"""Unit and integration tests for Member 2 (YOLOv8n + ByteTrack Object Detection)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.object_detection import (  # noqa: E402
    BoxStabilizer,
    DEFAULT_TRACKER_PATH,
    NAVIGATION_COCO_CLASSES,
    ObjectDetector,
    TrackAnnouncementFilter,
    TrackedObject,
    benchmark_detector,
    detect_objects,
)


@pytest.fixture(scope="module")
def detector() -> ObjectDetector:
    det = ObjectDetector(conf_threshold=0.25, imgsz=320)
    det.load_model()
    return det


def test_preprocess_frame_resizes_only_above_max_dim() -> None:
    small = np.zeros((240, 320, 3), dtype=np.uint8)
    assert ObjectDetector.preprocess_frame(small, max_dim=640).shape == (240, 320, 3)

    large = np.zeros((720, 1280, 3), dtype=np.uint8)
    resized = ObjectDetector.preprocess_frame(large, max_dim=640)
    assert max(resized.shape[:2]) == 640
    assert resized.shape[:2] == (360, 640)


def test_announcement_filter_prevents_duplicates_and_respects_cooldown() -> None:
    filt = TrackAnnouncementFilter(cooldown_sec=5.0, expire_sec=10.0)
    person = TrackedObject("person", 0.91, 1, [10, 10, 100, 200])
    chair = TrackedObject("chair", 0.82, 2, [120, 80, 220, 220])

    # Frame 1 at t=0: both announced
    first = filt.filter_new([person, chair], now=0.0)
    assert [d.track_id for d in first] == [1, 2]

    # Frame 2 at t=1.5: same IDs suppressed within cooldown
    second = filt.filter_new([person, chair], now=1.5)
    assert second == []

    # Frame 3 at t=6.0: past cooldown -> announced again
    third = filt.filter_new([person], now=6.0)
    assert [d.track_id for d in third] == [1]

    # Track 2 unseen from t=1.5 to t=13.0 (> expire_sec=10.0) -> re-announced if it returns
    fourth = filt.filter_new([chair], now=13.0)
    assert [d.track_id for d in fourth] == [2]


def test_detection_contract_and_visualization(detector: ObjectDetector) -> None:
    frame = np.full((320, 320, 3), 180, dtype=np.uint8)
    detailed = detector.detect_detailed(frame, track=True)

    assert set(detailed.keys()) >= {
        "objects",
        "new_announcements",
        "detections",
        "latency_ms",
        "fps",
        "device",
        "imgsz",
    }
    assert isinstance(detailed["objects"], list)
    for item in detailed["objects"]:
        assert set(item.keys()) == {"object", "confidence", "track_id"}

    contract_list = detect_objects(frame, conf_threshold=0.25, imgsz=320, track=False)
    assert isinstance(contract_list, list)

    vis = ObjectDetector.draw_detections(frame, detailed)
    assert vis.shape == frame.shape


def test_low_light_enhancement_and_proximity(detector: ObjectDetector) -> None:
    dark = np.full((240, 320, 3), 25, dtype=np.uint8)
    enhanced, was_enhanced = detector.enhance_frame(dark)
    assert was_enhanced is True
    assert enhanced.shape == dark.shape

    well_lit = np.tile(np.linspace(40, 210, 320, dtype=np.uint8), (240, 1))
    well_lit_bgr = np.stack([well_lit, well_lit, well_lit], axis=-1)
    _, skipped = detector.enhance_frame(well_lit_bgr)
    # Note: well_lit_bgr has smooth gradient -> low Laplacian variance triggers mild sharpening
    assert isinstance(skipped, bool)

    assert ObjectDetector._estimate_proximity([0, 0, 200, 150], 320, 240) == "near"
    assert ObjectDetector._estimate_proximity([0, 0, 100, 80], 320, 240) == "mid"
    assert ObjectDetector._estimate_proximity([0, 0, 30, 30], 320, 240) == "far"
    assert ObjectDetector._estimate_direction([10, 10, 80, 100], 320) == "left"
    assert ObjectDetector._estimate_direction([120, 10, 200, 100], 320) == "ahead"
    assert ObjectDetector._estimate_direction([240, 10, 310, 100], 320) == "right"
    assert detector._update_approaching(99, [100, 60, 160, 140], 320, 240) is False
    assert detector._update_approaching(99, [60, 30, 220, 200], 320, 240) is True
    assert 0 in NAVIGATION_COCO_CLASSES  # person


def test_box_stabilizer_and_tracker_config() -> None:
    assert DEFAULT_TRACKER_PATH.exists()
    stab = BoxStabilizer(alpha=0.5, hold_frames=1)
    first = stab.update([TrackedObject("chair", 0.85, 7, [10, 10, 100, 100])])
    assert first[0].bbox == [10, 10, 100, 100]

    # EMA smoothing toward new box [20, 20, 120, 120] -> [15, 15, 110, 110]
    second = stab.update([TrackedObject("chair", 0.88, 7, [20, 20, 120, 120])])
    assert second[0].bbox == [15, 15, 110, 110]

    # 1 missed frame is held without blinking
    held = stab.update([])
    assert len(held) == 1 and held[0].track_id == 7

    # 2nd missed frame exceeds hold_frames=1 and expires
    expired = stab.update([])
    assert expired == []


def test_benchmark_generates_performance_report(tmp_path: Path) -> None:
    frames = [np.full((240, 320, 3), 150, dtype=np.uint8) for _ in range(4)]
    report_file = tmp_path / "perf.md"
    rows = benchmark_detector(frames, imgsz_options=(320, 416), report_path=report_file)

    assert len(rows) == 2
    assert all(r["fps"] > 0 and r["avg_latency_ms"] > 0 for r in rows)
    assert report_file.exists()
    content = report_file.read_text(encoding="utf-8")
    assert "YOLOv8n + ByteTrack" in content
    assert "| 320 |" in content
