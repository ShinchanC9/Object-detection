"""Distance sensor communication over serial (Member 1: ESP32 + VL53L0X time-of-flight sensors).

Accepted line formats (one reading per line, centimetres unless a unit is given):
    {"front_distance": 65, "left_distance": 110, "right_distance": 90}   <- team spec format
    {"front": 65, "left": 110}      F:65,L:110,R:90
    85      85.4      D:85      distance=85 cm      850 mm      {"distance_cm": 85}   <- front only
VL53L0X reports 8190/8191 mm (819 cm) when nothing is in range: treated as "clear".
0 / negative values are sensor errors and ignored.
Command lines (e.g. a push button on the spectacles):
    OCR   READ   BTN:OCR   {"cmd": "read"}   -> request text reading

Parsed readings are a dict such as ``{"front": 65.0, "left": None}``:
a number = obstacle distance in cm, None = clear (out of range).
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from typing import Callable, Optional

from config import SENSOR_OUT_OF_RANGE_CM, SENSOR_STALE_SEC, SERIAL_BAUDRATE, SERIAL_PORT

Readings = dict[str, Optional[float]]
DistanceCallback = Callable[[Readings, float], None]  # (readings, monotonic timestamp)
StatusCallback = Callable[[str], None]
CommandCallback = Callable[[str], None]

DIRECTIONS = ("front", "left", "right")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_DIRECTION_RE = re.compile(r"\b([FLR])\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
# Whole-line formats only, so firmware log lines ("=== ... Member 1 ===", "[READY] http://192.168.4.1:81")
# are never mistaken for distances.
_NUM = r"-?\d+(?:\.\d+)?"
_DIRECTIONAL_LINE_RE = re.compile(rf"\s*[FLR]\s*[:=]\s*{_NUM}(?:\s*[,; ]\s*[FLR]\s*[:=]\s*{_NUM})*\s*", re.IGNORECASE)
_PLAIN_LINE_RE = re.compile(rf"\s*(?:(?:d|dist|distance|range)\s*[:= ]\s*)?({_NUM})\s*(cm|mm|m)?\s*", re.IGNORECASE)
_COMMANDS = {"OCR": "ocr", "READ": "ocr", "BTN:OCR": "ocr", "BTN": "ocr"}
_JSON_KEYS = {
    "front": ("front_distance", "front", "distance_cm", "distance", "cm", "d"),
    "left": ("left_distance", "left"),
    "right": ("right_distance", "right"),
}
_LETTER = {"F": "front", "L": "left", "R": "right"}


def _value(raw: object) -> tuple[bool, Optional[float]]:
    """(valid, cm). Out of range -> (True, None) = clear; errors -> (False, None)."""
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False, None
    if math.isnan(value) or value <= 0:
        return False, None
    if value >= SENSOR_OUT_OF_RANGE_CM:
        return True, None
    return True, value


def _result(pairs: dict[str, object]) -> tuple[str, Optional[object]]:
    readings: Readings = {}
    for direction, raw in pairs.items():
        ok, cm = _value(raw)
        if ok:
            readings[direction] = cm
    return ("distance", readings) if readings else ("invalid", None)


def parse_line(line: str) -> tuple[str, Optional[object]]:
    """Return ("distance", {"front": cm|None, ...}) | ("command", name) | ("invalid", None)."""
    line = line.strip()
    if not line:
        return "invalid", None
    if line.upper() in _COMMANDS:
        return "command", _COMMANDS[line.upper()]
    if line.startswith("{"):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return "invalid", None
        if not isinstance(data, dict):
            return "invalid", None
        if str(data.get("cmd", "")).upper() in _COMMANDS:
            return "command", _COMMANDS[str(data["cmd"]).upper()]
        pairs = {}
        for direction, keys in _JSON_KEYS.items():
            key = next((k for k in keys if k in data), None)
            if key is not None:
                pairs[direction] = data[key]
        return _result(pairs)
    if _DIRECTIONAL_LINE_RE.fullmatch(line):
        directional = _DIRECTION_RE.findall(line)
        return _result({_LETTER[letter.upper()]: value for letter, value in directional})
    match = _PLAIN_LINE_RE.fullmatch(line)
    if match is None:
        return "invalid", None  # log text, banners, URLs, ...
    value = float(match.group(1))
    unit = (match.group(2) or "cm").lower()
    if unit == "mm":
        value /= 10.0
    elif unit == "m":
        value *= 100.0
    return _result({"front": value})


class _SensorBase:
    def __init__(
        self,
        on_distance: Optional[DistanceCallback] = None,
        on_status: Optional[StatusCallback] = None,
        on_command: Optional[CommandCallback] = None,
        stale_after: float = SENSOR_STALE_SEC,
    ) -> None:
        self.on_distance = on_distance
        self.on_status = on_status
        self.on_command = on_command
        self.stale_after = stale_after
        self.latest: Readings = {}
        self._last_time = 0.0
        self._connected: Optional[bool] = None  # None = unknown, so the first state is always reported
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.readings = 0

    @property
    def connected(self) -> bool:
        return bool(self._connected) and (time.monotonic() - self._last_time) < self.stale_after

    def get_distance(self, direction: str = "front") -> Optional[float]:
        """Latest distance in cm for ``direction`` (None = clear, unknown or sensor lost)."""
        return self.latest.get(direction) if self.connected else None

    def get_distances(self) -> Readings:
        return dict(self.latest) if self.connected else {}

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=type(self).__name__, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _loop(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _set_connected(self, value: bool) -> None:
        if value != self._connected:
            self._connected = value
            if self.on_status is not None:
                self.on_status("sensor_connected" if value else "sensor_disconnected")

    def _handle_line(self, line: str) -> None:
        kind, value = parse_line(line)
        if kind == "distance":
            now = time.monotonic()
            self.latest.update(value)  # type: ignore[arg-type]
            self._last_time = now
            self.readings += 1
            self._set_connected(True)
            if self.on_distance is not None:
                self.on_distance(dict(value), now)  # type: ignore[arg-type]
        elif kind == "command" and self.on_command is not None:
            self._last_time = time.monotonic()
            self.on_command(str(value))

    def _check_stale(self) -> None:
        if self._connected and (time.monotonic() - self._last_time) > self.stale_after:
            self._set_connected(False)

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while self._running and time.monotonic() < end:
            time.sleep(0.05)


class SerialDistanceSensor(_SensorBase):
    """Reads distance lines from a serial port, reconnecting if the cable or board drops."""

    def __init__(self, port: str = SERIAL_PORT, baudrate: int = SERIAL_BAUDRATE, **kwargs) -> None:
        super().__init__(**kwargs)
        self.port = port
        self.baudrate = baudrate
        self.last_error: Optional[str] = None

    def _loop(self) -> None:
        import serial  # pyserial

        while self._running:
            try:
                with serial.Serial(self.port, self.baudrate, timeout=0.5) as conn:
                    conn.reset_input_buffer()
                    while self._running:
                        raw = conn.readline()
                        if raw:
                            self._handle_line(raw.decode("utf-8", errors="ignore"))
                        self._check_stale()
            except Exception as exc:  # noqa: BLE001 - SerialException, OSError on unplug, etc.
                self.last_error = str(exc)
                self._set_connected(False)
                self._sleep(2.0)


class HttpDistanceSensor(_SensorBase):
    """Polls an ESP32 Wi-Fi endpoint returning the same JSON, e.g. http://192.168.4.1/distance."""

    def __init__(self, url: str, poll_hz: float = 20.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.url = url
        self.poll_hz = poll_hz
        self.last_error: Optional[str] = None

    def _loop(self) -> None:
        from urllib.request import urlopen

        while self._running:
            t0 = time.monotonic()
            try:
                with urlopen(self.url, timeout=0.5) as resp:
                    self._handle_line(resp.read().decode("utf-8", errors="ignore"))
            except Exception as exc:  # noqa: BLE001 - network hiccup: retry
                self.last_error = str(exc)
                if self._connected is None:
                    self._set_connected(False)
            self._check_stale()
            self._sleep(max(0.0, 1.0 / self.poll_hz - (time.monotonic() - t0)))


class SimulatedDistanceSensor(_SensorBase):
    """Simulates walking toward a wall and back (front 200 -> 30 -> 200 cm) past a wall on the left."""

    def __init__(self, period_sec: float = 12.0, rate_hz: float = 10.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.period_sec = period_sec
        self.rate_hz = rate_hz

    def _loop(self) -> None:
        t0 = time.monotonic()
        while self._running:
            phase = ((time.monotonic() - t0) % self.period_sec) / self.period_sec
            front = 30.0 + 170.0 * abs(1.0 - 2.0 * phase)
            left = 40.0 if 0.2 < phase < 0.4 else 8190.0  # wall on the left for a while
            self._handle_line(json.dumps(
                {"front_distance": round(front, 1), "left_distance": left, "right_distance": 8190}
            ))
            self._sleep(1.0 / self.rate_hz)


def create_sensor(spec: str, **callbacks) -> Optional[_SensorBase]:
    """``spec``: a port such as COM3 or /dev/ttyUSB0, an http:// URL, ``sim`` or ``none``."""
    spec = (spec or "none").strip()
    if spec.lower() in ("none", "off", ""):
        return None
    if spec.lower() in ("sim", "simulate", "simulated"):
        return SimulatedDistanceSensor(**callbacks)
    if spec.lower().startswith("http"):
        return HttpDistanceSensor(spec, **callbacks)
    return SerialDistanceSensor(port=spec, **callbacks)
