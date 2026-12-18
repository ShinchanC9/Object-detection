"""Turns module outputs into short spoken announcements (Member 4, Task 2).

Inputs follow the formats agreed between team members:
* Object detection (Member 2): ``[{"label": str, "confidence": float, "bbox": [x1, y1, x2, y2] | None,
                                 "track_id": int | None}, ...]``  (see integration/detector.py)
* Distance sensors (Member 1):  ``{"front": cm | None, "left": ..., "right": ...}`` or one float (front)
* OCR (Member 3):              ``{"text": str, "confidence": float}``
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Optional, Sequence, Union

from config import (
    CLOSE_OBJECT_AREA_RATIO,
    DETECTION_MIN_CONFIDENCE,
    DISTANCE_CRITICAL_CM,
    DISTANCE_MAX_VALID_CM,
    DISTANCE_WARNING_CM,
    HAZARD_LABELS,
    SIDE_WARNING_CM,
)
from voice.alert_manager import Alert, AlertManager, Priority

MAX_ESTIMATED_DISTANCE_M = 6.0  # AI depth beyond this is too uncertain (and not urgent) to speak
VERY_CLOSE_ESTIMATED_M = 1.0

_NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_IRREGULAR_PLURALS = {"person": "people", "bus": "buses", "knife": "knives", "mouse": "mice"}
# Already plural / no plural form: "Two stairs", not "Two stairses"
_UNCOUNTABLE = {"stairs", "scissors", "glasses", "sheep", "skis"}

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
NO_TEXT_MESSAGE = "No readable text found. Try moving closer or improving the light."


def number_to_words(n: int) -> str:
    return _NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else str(n)


def pluralize(label: str, count: int) -> str:
    if count == 1:
        return label
    words = label.split()
    last = words[-1]
    if last in _UNCOUNTABLE:
        pass
    elif last in _IRREGULAR_PLURALS:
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
    centimetres = int(round(distance_cm / 10.0) * 10) or 10
    if centimetres < 100:
        return f"{centimetres} centimetres"
    metres = round(distance_cm / 100.0, 1)
    if metres == int(metres):
        metres_text = str(int(metres))
    else:
        metres_text = f"{metres:.1f}"
    return f"{metres_text} metre" + ("" if metres == 1 else "s")


def describe_estimated_distance(distance_m: float) -> str:
    """Camera (AI depth) estimates are approximate: say "about", round to half metres beyond 1 m."""
    if distance_m < 1.0:
        return "less than 1 metre"
    half_metres = round(distance_m * 2.0) / 2.0
    text = str(int(half_metres)) if half_metres == int(half_metres) else f"{half_metres:.1f}"
    return f"about {text} metre" + ("" if half_metres == 1 else "s")


_DIRECTION_PHRASES = {"left": "on your left", "right": "on your right", "ahead": "ahead", "center": "ahead"}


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
        side_warning_cm: float = SIDE_WARNING_CM,
    ) -> None:
        self.alerts = alerts
        self.side_warning_cm = side_warning_cm
        self.max_scene_items = max_scene_items
        self.critical_cm = critical_cm
        self.warning_cm = warning_cm
        self.min_detection_confidence = min_detection_confidence

    # ---------------------------------------------------------- obstacles
    def obstacle_message(self, direction: str, distance_cm: Optional[float]) -> Optional[tuple[str, Priority, str]]:
        """(text, priority, key) for one sensor direction, or None if nothing to say."""
        if distance_cm is None or distance_cm <= 0 or distance_cm > DISTANCE_MAX_VALID_CM:
            return None
        spoken = describe_distance(distance_cm)
        if direction == "front":
            if distance_cm < self.critical_cm:
                return f"Stop. Obstacle, {spoken}.", Priority.CRITICAL, "obstacle:front:critical"
            if distance_cm < self.warning_cm:
                return f"Obstacle ahead, {spoken}.", Priority.HIGH, "obstacle:front:warning"
        elif direction in ("left", "right") and distance_cm < self.side_warning_cm:
            return f"Obstacle on your {direction}, {spoken}.", Priority.HIGH, f"obstacle:{direction}"
        return None

    def announce_distance(
        self,
        readings: Union[float, dict[str, Optional[float]], None],
        source_time: Optional[float] = None,
    ) -> list[Alert]:
        """Warn about obstacles from the front/left/right distance sensors.

        Front obstacles block the path: "Stop" below ``critical_cm``, a warning below
        ``warning_cm``. Side obstacles are only announced when close (``side_warning_cm``).
        Each direction has its own duplicate key, so a wall on the left doesn't hide
        a new obstacle in front.
        """
        if not isinstance(readings, dict):
            readings = {"front": readings}
        queued = []
        for direction in ("front", "left", "right"):
            message = self.obstacle_message(direction, readings.get(direction))
            if message is None:
                continue
            text, priority, key = message
            alert = self.alerts.submit(text, priority, category="obstacle", key=key, source_time=source_time)
            if alert is not None:
                queued.append(alert)
        return queued

    def phrase_vocabulary(self) -> list[tuple[str, Priority]]:
        """Every fixed sentence the system can say, for pre-rendering as low-latency audio clips."""
        phrases: dict[str, Priority] = {}
        for cm in range(1, int(DISTANCE_MAX_VALID_CM) + 1):
            for direction in ("front", "left", "right"):
                message = self.obstacle_message(direction, float(cm))
                if message is not None:
                    phrases.setdefault(message[0], message[1])
        for text, priority in STATUS_MESSAGES.values():
            phrases.setdefault(text, priority)
        phrases.setdefault(NO_TEXT_MESSAGE, Priority.NORMAL)
        return list(phrases.items())

    # ---------------------------------------------------------- objects
    def announce_objects(
        self,
        detections: Iterable[dict[str, Any]],
        frame_width: int,
        frame_height: int,
        distance_cm: Optional[float] = None,
        source_time: Optional[float] = None,
    ) -> list[Alert]:
        """Announce detected objects, grouped by label and position.

        * Hazards (vehicles) and objects that fill a large part of the frame straight
          ahead are separate HIGH-priority alerts.
        * Other objects are combined into one sentence per frame (the
          ``max_scene_items`` closest), e.g. "Two chairs on your left. Door ahead."
          A newer frame's sentence replaces an unspoken older one.
        * Duplicate suppression: with ByteTrack ``track_id`` s, an object is announced once
          while it stays tracked, even if it moves across the view. Without IDs it
          works per (label, position).
        * Detections without a bbox use the detector's ``direction`` if given, else "ahead".
        * ``approaching`` (Member 2: the box grows across frames) is announced as
          "Person approaching ahead"; HIGH priority when it is in front.
        * If the front distance sensor has a reading, objects ahead are announced with that distance.
          Otherwise an AI depth estimate (``distance_m`` on the detection) is used: "about 2 metres".
        * ``hazard: True`` (the hazard model: stairs, potholes, ...) makes an object urgent like vehicles.
        """
        has_distance = distance_cm is not None and 0 < distance_cm <= DISTANCE_MAX_VALID_CM
        frame_area = max(1.0, float(frame_width) * float(frame_height))
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for det in detections:
            if float(det.get("confidence", 0.0)) < self.min_detection_confidence:
                continue
            label = str(det["label"]).strip().lower()
            bbox = det.get("bbox")
            if bbox is not None:
                position = horizontal_position(bbox, frame_width)
            else:
                position = _DIRECTION_PHRASES.get(str(det.get("direction", "ahead")).lower(), "ahead")
            groups[(label, position)].append(det)

        def area_ratio(det: dict[str, Any]) -> float:
            if det.get("bbox") is None:
                return 0.0
            x1, y1, x2, y2 = (float(v) for v in det["bbox"])
            return max(0.0, x2 - x1) * max(0.0, y2 - y1) / frame_area

        queued: list[Alert] = []
        scene_parts: list[str] = []
        scene_keys: list[str] = []
        # Most important first: hazards, then the closest (largest) objects
        def is_hazard(label: str, dets: list[dict[str, Any]]) -> bool:
            return label in HAZARD_LABELS or any(d.get("hazard") for d in dets)

        def estimated_m(dets: list[dict[str, Any]]) -> Optional[float]:
            values = [float(d["distance_m"]) for d in dets
                      if d.get("distance_m") is not None and 0 < float(d["distance_m"]) <= MAX_ESTIMATED_DISTANCE_M]
            return min(values) if values else None

        ordered = sorted(
            groups.items(),
            key=lambda kv: (
                not is_hazard(kv[0][0], kv[1]),
                estimated_m(kv[1]) if estimated_m(kv[1]) is not None else 99.0,
                -max(area_ratio(d) for d in kv[1]),
            ),
        )
        for (label, position), dets in ordered:
            count = len(dets)
            est_m = estimated_m(dets)
            very_close = max(area_ratio(d) for d in dets) >= CLOSE_OBJECT_AREA_RATIO or (
                est_m is not None and est_m < VERY_CLOSE_ESTIMATED_M
            )
            hazard = is_hazard(label, dets)
            approaching = any(d.get("approaching") for d in dets)
            group_key = f"object:{label}:{position}:{'close' if very_close else 'far'}"
            # "approaching" is new information about an already-announced object: its own keys
            suffix = ":approaching" if approaching else ""
            group_key += suffix
            track_keys = [f"object:track:{d['track_id']}{suffix}" for d in dets if d.get("track_id") is not None]
            # Tracked objects: skip only if every object in the group was already announced
            dedup_keys = track_keys if len(track_keys) == count else [group_key]
            noun = label if count == 1 else f"{number_to_words(count)} {pluralize(label, count)}"
            if approaching:
                text = f"{noun.capitalize()} approaching {position}"
            else:
                text = f"{noun.capitalize()} {'very close ' if very_close else ''}{position}"
            if position == "ahead" and has_distance:
                text += f", {describe_distance(distance_cm)}"  # type: ignore[arg-type]
            elif est_m is not None:
                text += f", {describe_estimated_distance(est_m)}"
            text += "."

            urgent = hazard or (very_close and position == "ahead") or (approaching and position == "ahead")
            if urgent or len(scene_parts) < self.max_scene_items:
                if self.alerts.check_duplicate(dedup_keys, "object"):
                    continue
            if urgent:
                alert = self.alerts.submit(
                    text, Priority.HIGH, category="object", key=group_key, cooldown=0.0,
                    extra_keys=tuple(track_keys), source_time=source_time,
                )
                if alert is not None:
                    queued.append(alert)
            elif len(scene_parts) < self.max_scene_items:
                scene_parts.append(text)
                scene_keys.extend([group_key, *track_keys])

        if scene_parts:
            alert = self.alerts.submit(
                " ".join(scene_parts),
                Priority.NORMAL,
                category="object",
                key="object:scene",
                cooldown=0.0,  # the parts were already filtered for duplicates
                extra_keys=tuple(scene_keys),
                source_time=source_time,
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
            spoken = NO_TEXT_MESSAGE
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
