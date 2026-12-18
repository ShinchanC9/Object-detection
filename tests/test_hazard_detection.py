"""Tests for the hazard-detection package (no GPU, network or weights needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hazard_detection import dataset as ds  # noqa: E402
from hazard_detection.classes import CLASS_NAMES, spoken_label  # noqa: E402
from hazard_detection.detector import HazardDetector  # noqa: E402


# ----------------------------------------------------------------------------- fake YOLO
class _Tensor:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _Tensor(xyxy), _Tensor(conf), _Tensor(cls)

    def __len__(self):
        return len(self.conf.tolist())


class _Result:
    def __init__(self, boxes, names):
        self.boxes, self.names = boxes, names


class _FakeYOLO:
    def __init__(self, boxes, names):
        self.result = _Result(boxes, names)
        self.calls = []

    def predict(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


def _detector_with(boxes, names=None) -> tuple[HazardDetector, _FakeYOLO]:
    det = HazardDetector(model_path="unused.pt", conf_threshold=0.4, imgsz=416, device="cpu")
    fake = _FakeYOLO(boxes, names or dict(enumerate(CLASS_NAMES)))
    det.model, det.device, det.half = fake, "cpu", False
    return det, fake


def test_detect_output_format_and_labels():
    boxes = _Boxes([[10, 20, 110, 220], [0.5, 1.5, 30.25, 40.0]], [0.91, 0.55], [0.0, 3.0])
    det, fake = _detector_with(boxes)
    out = det.detect(np.zeros((240, 320, 3), np.uint8))

    assert [set(d) for d in out] == [{"label", "confidence", "bbox", "track_id", "hazard"}] * 2
    assert out[0] == {"label": "stairs", "confidence": pytest.approx(0.91), "bbox": [10.0, 20.0, 110.0, 220.0],
                      "track_id": None, "hazard": True}
    assert out[1]["label"] == "pole"
    assert all(isinstance(v, float) for d in out for v in d["bbox"])
    assert isinstance(out[0]["confidence"], float)
    assert fake.calls[0]["conf"] == 0.4 and fake.calls[0]["imgsz"] == 416


def test_detect_maps_raw_model_names_to_spoken_words():
    boxes = _Boxes([[0, 0, 5, 5], [0, 0, 6, 6]], [0.8, 0.7], [0, 1])
    det, _ = _detector_with(boxes, names={0: "Electrical Pole", 1: "Stairs"})
    assert [d["label"] for d in det.detect(np.zeros((8, 8, 3), np.uint8))] == ["pole", "stairs"]


def test_detect_empty_result():
    det, _ = _detector_with(_Boxes([], [], []))
    assert det.detect(np.zeros((8, 8, 3), np.uint8)) == []


def test_spoken_labels_cover_every_class():
    assert [spoken_label(n) for n in CLASS_NAMES] == ["stairs", "pothole", "door", "pole"]
    assert spoken_label("electrical_pole") == "pole"


def test_missing_weights_raises_with_training_command(tmp_path):
    det = HazardDetector(model_path=tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError, match="hazard_detection.train"):
        det.detect(np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(FileNotFoundError):
        det.load()  # alias used by integration.ai_models


def test_invalid_conf_threshold():
    with pytest.raises(ValueError):
        HazardDetector(conf_threshold=1.5)


# ----------------------------------------------------------------------------- dataset helpers
def test_coco_to_yolo_converts_and_clips():
    # 100x50 box at (20, 10) in a 200x100 image
    assert ds.coco_to_yolo(1, 20, 10, 100, 50, 200, 100) == pytest.approx((1, 0.35, 0.35, 0.5, 0.5))
    clipped = ds.coco_to_yolo(1, 150, 50, 100, 100, 200, 100)  # spills over right/bottom edge
    assert clipped == pytest.approx((1, 0.875, 0.75, 0.25, 0.5))
    assert ds.coco_to_yolo(1, 10, 10, 0.1, 10, 200, 100) is None  # degenerate width
    assert ds.coco_to_yolo(1, 0, 0, 10, 10, 0, 100) is None


def test_corners_to_yolo_open_images():
    assert ds.corners_to_yolo(2, 0.1, 0.5, 0.2, 0.6) == pytest.approx((2, 0.3, 0.4, 0.4, 0.4))


def test_remap_rod_boxes_keeps_only_hazard_classes():
    raw = json.dumps([
        {"class_id": 4, "x_center": 0.5, "y_center": 0.5, "width": 0.2, "height": 0.4},   # Stairs
        {"class_id": 2, "x_center": 0.1, "y_center": 0.1, "width": 0.1, "height": 0.1},   # Car (COCO) dropped
        {"class_id": 6, "x_center": 0.95, "y_center": 0.5, "width": 0.2, "height": 0.4},  # Pole, clipped at x=1
    ])
    boxes = ds.remap_rod_boxes(raw)
    assert [b[0] for b in boxes] == [CLASS_NAMES.index("stairs"), CLASS_NAMES.index("pole")]
    assert boxes[1] == pytest.approx((3, 0.925, 0.5, 0.15, 0.4))
    assert ds.remap_rod_boxes("") == []
    wide_pole = json.dumps([{"class_id": 6, "x_center": 0.5, "y_center": 0.8, "width": 0.5, "height": 0.03}])
    assert ds.remap_rod_boxes(wide_pole) == []  # mislabelled kerb/divider, not a pole


def test_label_round_trip():
    boxes = [(0, 0.5, 0.25, 0.1, 0.2), (3, 0.123456, 0.5, 0.3, 0.4)]
    text = ds.format_label(boxes)
    assert text.splitlines()[0] == "0 0.500000 0.250000 0.100000 0.200000"
    parsed = ds.parse_label(text)
    assert [b[0] for b in parsed] == [0, 3]
    assert [v for b in parsed for v in b[1:]] == pytest.approx([v for b in boxes for v in b[1:]])


def test_select_capped_respects_caps_and_is_deterministic():
    recs = [ds.Record("s", f"k{i}", "u", "train", [(0, 0.5, 0.5, 0.1, 0.1)]) for i in range(10)]
    recs += [ds.Record("s", f"p{i}", "u", "train", [(3, 0.5, 0.5, 0.1, 0.1)]) for i in range(3)]
    caps = {("stairs", "train"): 4, ("pole", "train"): 2}
    first = ds.select_capped(recs, caps)
    assert [r.uid for r in first] == [r.uid for r in ds.select_capped(list(reversed(recs)), caps)]
    assert sum(0 in r.class_ids() for r in first) == 4
    assert sum(3 in r.class_ids() for r in first) == 2


def test_dedupe_hash_is_flip_invariant_and_val_wins():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    other = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    h = ds.dedupe_hash(img)
    assert ds.dedupe_hash(img[:, ::-1].copy()) == h
    keep = ds.resolve_duplicates([("a_train", "train", h), ("b_val", "val", h), ("c", "train", ds.dedupe_hash(other))])
    assert keep == {"b_val", "c"}


def test_class_balance_and_data_yaml(tmp_path):
    report = ds.class_balance([("train", [(0, .5, .5, .1, .1), (0, .2, .2, .1, .1)]), ("val", [(1, .5, .5, .1, .1)])])
    assert report["train"]["images"] == 1
    assert report["train"]["classes"]["stairs"] == {"images": 1, "boxes": 2}
    assert report["val"]["classes"]["pothole"] == {"images": 1, "boxes": 1}
    text = ds.write_data_yaml(tmp_path).read_text()
    assert "train: images/train" in text and "3: pole" in text


def test_wearable_degrade_keeps_shape_and_dtype():
    from hazard_detection.train import WearableDegrade

    img = np.full((416, 416, 3), 128, np.uint8)
    out = WearableDegrade(p=1.0)({"img": img.copy()})["img"]
    assert out.shape == img.shape and out.dtype == np.uint8
