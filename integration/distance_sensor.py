"""Distance sensor communication over serial (ESP32 / Arduino + ultrasonic or ToF sensor).

Accepted line formats from the microcontroller (one reading per line):
    85            85.4          D:85          distance=85 cm
    {"distance_cm": 85}         {"distance": 85}
Command lines (e.g. a push button on the spectacles):
    OCR   READ   BTN:OCR        -> request text reading
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from typing import Callable, Optional

from config import DISTANCE_MAX_VALID_CM, SENSOR_STALE_SEC, SERIAL_BAUDRATE, SERIAL_PORT

DistanceCallback = Callable[[float], None]
StatusCallback = Callable[[str], None]
CommandCallback = Callable[[str], None]

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_COMMANDS = {"OCR": "ocr", "READ": "ocr", "BTN:OCR": "ocr", "BTN": "ocr"}


def parse_line(line: str) -> tuple[str, Optional[object]]:
    """Return ("distance", cm) | ("command", name) | ("invalid", None)."""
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
        if isinstance(data, dict):
            if str(data.get("cmd", "")).upper() in _COMMANDS:
                return "command", _COMMANDS[str(data["cmd"]).upper()]
            for key in ("distance_cm", "distance", "cm", "d"):
                if key in data:
                    try:
                        value = float(data[key])
                    except (TypeError, ValueError):
                        return "invalid", None
                    return _validated(value)
        return "invalid", None
    match = _NUMBER_RE.search(line)
    if match is None:
        return "invalid", None
    value = float(match.group())
    if "mm" in line.lower():
        value /= 10.0
    elif re.search(r"\d\s*m\b", line.lower()):
        value *= 100.0
    return _validated(value)


def _validated(value: float) -> tuple[str, Optional[object]]:
    if math.isnan(value) or value <= 0 or value > DISTANCE_MAX_VALID_CM * 2:
        return "invalid", None  # 0 / negative / absurd = sensor error or out of range
    return "distance", value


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
        self.latest_cm: Optional[float] = None
        self._last_time = 0.0
        self._connected: Optional[bool] = None  # None = unknown, so the first state is always reported
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.readings = 0

    @property
    def connected(self) -> bool:
        return bool(self._connected) and (time.monotonic() - self._last_time) < self.stale_after

    def get_distance(self) -> Optional[float]:
        return self.latest_cm if self.connected else None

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
            self.latest_cm = float(value)  # type: ignore[arg-type]
            self._last_time = time.monotonic()
            self.readings += 1
            self._set_connected(True)
            if self.on_distance is not None:
                self.on_distance(self.latest_cm)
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


class SimulatedDistanceSensor(_SensorBase):
    """Simulates walking toward and away from a wall (300 cm -> 30 cm -> 300 cm)."""

    def __init__(self, period_sec: float = 12.0, rate_hz: float = 10.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.period_sec = period_sec
        self.rate_hz = rate_hz

    def _loop(self) -> None:
        t0 = time.monotonic()
        while self._running:
            phase = ((time.monotonic() - t0) % self.period_sec) / self.period_sec
            distance = 30.0 + 270.0 * abs(1.0 - 2.0 * phase)
            self._handle_line(f"{distance:.1f}")
            self._sleep(1.0 / self.rate_hz)


def create_sensor(spec: str, **callbacks) -> Optional[_SensorBase]:
    """``spec``: a port such as COM3 or /dev/ttyUSB0, ``sim`` or ``none``."""
    spec = (spec or "none").strip()
    if spec.lower() in ("none", "off", ""):
        return None
    if spec.lower() in ("sim", "simulate", "simulated"):
        return SimulatedDistanceSensor(**callbacks)
    return SerialDistanceSensor(port=spec, **callbacks)
