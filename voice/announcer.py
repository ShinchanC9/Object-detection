"""Turns module outputs into short spoken announcements (Member 4, Task 2).

Inputs follow the formats agreed between team members:
* Object detection (Member 2): ``[{"label": str, "confidence": float, "bbox": [x1, y1, x2, y2]}, ...]``
* Distance sensor:             distance in centimetres (float) or None
* OCR (Member 3):              ``{"text": str, "confidence": float}``
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Optional, Sequence

from config import (
    CLOSE_OBJECT_AREA_RATIO,
    DETECTION_MIN_CONFIDENCE,
    DISTANCE_CRITICAL_CM,
    DISTANCE_MAX_VALID_CM,
    DISTANCE_WARNING_CM,
    HAZARD_LABELS,
)
from voice.alert_manager import Alert, AlertManager, Priority

_NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_IRREGULAR_PLURALS = {"person": "people", "bus": "buses", "knife": "knives", "mouse": "mice"}

# Status events -> (spoken text, priority)
STATUS_MESSAGES: dict[str, tuple[str, Priority]] = {
    "system_ready": ("Smart spectacles ready.", Priority.LOW),
    "system_stopping": ("Shutting down.", Priority.LOW),
    "camera_connected": ("Camera connected.", Priority.LOW),
    "camera_disconnected": ("Camera disconnected.", Priority.HIGH),
    "sensor_connected": ("Distance sensor connected.", Priority.LOW),
    "sensor_disconnected": ("Distance sensor not responding. Walk carefully.", Priority.HIGH),
    "detector_unavailable": ("Object detection is not available.", Priority.HIGH),
    "ocr_unavailable": ("Text reading is not available.", Priority.HIGH),
    "ocr_started": ("Reading text. Hold still.", Priority.LOW),
}
ACKNOWLEDGEMENT_EVENTS = {"ocr_started"}


def number_to_words(n: int) -> str:
    return _NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else str(n)


def pluralize(label: str, count: int) -> str:
    if count == 1:
        return label
    words = label.split()
    last = words[-1]
    if last in _IRREGULAR_PLURALS:
        last = _IRREGULAR_PLURALS[last]
    elif last.endswith(("s", "x", "ch", "sh")):
        last += "es"
    elif last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        last = last[:-1] + "ies"
    else:
        last += "s"
    return " ".join(words[:-1] + [last])


def describe_distance(distance_cm: float) -> str:
    """Speak distances the way a person would: centimetres when close, metres beyond."""
    if distance_cm < 100:
        return f"{int(round(distance_cm / 10.0) * 10) or 10} centimetres"
    metres = round(distance_cm / 100.0, 1)
    if metres == int(metres):
        metres_text = str(int(metres))
    else:
        metres_text = f"{metres:.1f}"
    return f"{metres_text} metre" + ("" if metres == 1 else "s")


def horizontal_position(bbox: Sequence[float], frame_width: int) -> str:
    """Return 'on your left', 'ahead' or 'on your right' from the bbox centre."""
    x_center = (float(bbox[0]) + float(bbox[2])) / 2.0
    ratio = x_center / max(1.0, float(frame_width))
    if ratio < 1.0 / 3.0:
        return "on your left"
    if ratio > 2.0 / 3.0:
        return "on your right"
    return "ahead"


class Announcer:
    """Formats and routes every announcement through the ``AlertManager``."""

    def __init__(
        self,
        alerts: AlertManager,
        critical_cm: float = DISTANCE_CRITICAL_CM,
        warning_cm: float = DISTANCE_WARNING_CM,
        min_detection_confidence: float = DETECTION_MIN_CONFIDENCE,
        max_scene_items: int = 3,
    ) -> None:
        self.alerts = alerts
        self.max_scene_items = max_scene_items
        self.critical_cm = critical_cm
        self.warning_cm = warning_cm
        self.min_detection_confidence = min_detection_confidence

    # ---------------------------------------------------------- obstacles
    def announce_distance(self, distance_cm: Optional[float]) -> Optional[Alert]:
        """Warn about the nearest obstacle reported by the distance sensor."""
        if distance_cm is None or distance_cm <= 0 or distance_cm > DISTANCE_MAX_VALID_CM:
            return None
        if distance_cm < self.critical_cm:
            return self.alerts.submit(
                f"Stop. Obstacle, {describe_distance(distance_cm)}.",
                Priority.CRITICAL,
                category="obstacle",
                key="obstacle:critical",
            )
        if distance_cm < self.warning_cm:
            return self.alerts.submit(
                f"Obstacle ahead, {describe_distance(distance_cm)}.",
                Priority.HIGH,
                category="obstacle",
                key="obstacle:warning",
            )
        return None

    # ---------------------------------------------------------- objects
    def announce_objects(
        self,
        detections: Iterable[dict[str, Any]],
        frame_width: int,
        frame_height: int,
        distance_cm: Optional[float] = None,
    ) -> list[Alert]:
        """Announce detected objects, grouped by label and position.

        * Hazards (vehicles) and objects that fill a large part of the frame straight
          ahead are separate HIGH-priority alerts.
        * Other objects are combined into one sentence per frame (the
          ``max_scene_items`` closest), e.g. "Two chairs on your left. Door ahead."
          A newer frame's sentence replaces an unspoken older one.
        * Duplicate suppression works per (label, position): a person who stays in view
          is announced once, and a chair appearing on the left is still announced.
        * If the distance sensor has a reading, objects ahead are announced with that distance.
        """
        has_distance = distance_cm is not None and 0 < distance_cm <= DISTANCE_MAX_VALID_CM
        frame_area = max(1.0, float(frame_width) * float(frame_height))
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for det in detections:
            if float(det.get("confidence", 0.0)) < self.min_detection_confidence:
                continue
            label = str(det["label"]).strip().lower()
            groups[(label, horizontal_position(det["bbox"], frame_width))].append(det)

        def area_ratio(det: dict[str, Any]) -> float:
            x1, y1, x2, y2 = (float(v) for v in det["bbox"])
            return max(0.0, x2 - x1) * max(0.0, y2 - y1) / frame_area

        queued: list[Alert] = []
        scene_parts: list[str] = []
        scene_keys: list[str] = []
        # Most important first: hazards, then the closest (largest) objects
        ordered = sorted(
            groups.items(),
            key=lambda kv: (kv[0][0] not in HAZARD_LABELS, -max(area_ratio(d) for d in kv[1])),
        )
        for (label, position), dets in ordered:
            count = len(dets)
            very_close = max(area_ratio(d) for d in dets) >= CLOSE_OBJECT_AREA_RATIO
            hazard = label in HAZARD_LABELS
            key = f"object:{label}:{position}:{'close' if very_close else 'far'}"
            noun = label if count == 1 else f"{number_to_words(count)} {pluralize(label, count)}"
            text = f"{noun.capitalize()} {'very close ' if very_close else ''}{position}"
            if position == "ahead" and has_distance:
                text += f", {describe_distance(distance_cm)}"  # type: ignore[arg-type]
            text += "."

            if hazard or (very_close and position == "ahead"):
                alert = self.alerts.submit(text, Priority.HIGH, category="object", key=key)
                if alert is not None:
                    queued.append(alert)
            elif len(scene_parts) < self.max_scene_items and not self.alerts.check_duplicate(key, "object"):
                scene_parts.append(text)
                scene_keys.append(key)

        if scene_parts:
            alert = self.alerts.submit(
                " ".join(scene_parts),
                Priority.NORMAL,
                category="object",
                key="object:scene",
                cooldown=0.0,  # the parts were already filtered for duplicates
                extra_keys=tuple(scene_keys),
            )
            if alert is not None:
                queued.append(alert)
        return queued

    # ---------------------------------------------------------- OCR text
    def announce_text(self, ocr_result: Optional[dict[str, Any]]) -> Optional[Alert]:
        """Read out OCR text requested by the user."""
        text = (ocr_result or {}).get("text", "").strip()
        confidence = float((ocr_result or {}).get("confidence", 0.0))
        if not text:
            spoken = "No readable text found. Try moving closer or improving the light."
        elif confidence < 0.4:
            spoken = f"Text may be unclear. {text}"
        else:
            spoken = text
        return self.alerts.submit(spoken, Priority.NORMAL, category="text")

    # ---------------------------------------------------------- status & warnings
    def announce_status(self, event: str) -> Optional[Alert]:
        message, priority = STATUS_MESSAGES.get(event, (event.replace("_", " ").capitalize() + ".", Priority.LOW))
        category = "warning" if priority <= Priority.HIGH else "status"
        cooldown = 0.0 if event in ACKNOWLEDGEMENT_EVENTS else None  # always confirm user actions
        return self.alerts.submit(message, priority, category=category, key=f"status:{event}", cooldown=cooldown)

    def announce_warning(self, text: str, priority: Priority = Priority.HIGH) -> Optional[Alert]:
        return self.alerts.submit(text, priority, category="warning")
