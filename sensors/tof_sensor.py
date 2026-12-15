"""Member 1 — VL53L0X / VL53L1X Distance Sensor Reader & JSON Contract.

Supports reading distance JSON from:
1. USB Serial (`pyserial` line-delimited JSON from ESP32).
2. Wi-Fi HTTP JSON endpoint (e.g. `http://10.99.45.71/distance` for wireless power-bank operation).
3. Simulated / manual injection mode for offline testing before hardware wiring.

Matches Section 6 agreed JSON format:
{
  "front_distance": 65,
  "left_distance": 110,
  "right_distance": 90
}
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Optional
from urllib.request import urlopen


@dataclass(frozen=True)
class DistanceReading:
    """Normalized directional distance readings in centimetres (-1 means out-of-range/unwired)."""

    front_cm: Optional[float] = None
    left_cm: Optional[float] = None
    right_cm: Optional[float] = None

    @property
    def min_valid_cm(self) -> Optional[float]:
        valid = [d for d in (self.front_cm, self.left_cm, self.right_cm) if d is not None and d > 0]
        return min(valid) if valid else None

    @property
    def closest_direction(self) -> str:
        pairs = [
            ("front", self.front_cm),
            ("left", self.left_cm),
            ("right", self.right_cm),
        ]
        valid = [(name, val) for name, val in pairs if val is not None and val > 0]
        if not valid:
            return "front"
        return min(valid, key=lambda item: item[1])[0]

    def to_contract_dict(self) -> dict[str, Any]:
        return {
            "front_distance": self.front_cm,
            "left_distance": self.left_cm,
            "right_distance": self.right_cm,
        }


class ToFSensorReader:
    """Reads and smooths VL53L0X/VL53L1X distance JSON over Serial, Wi-Fi HTTP, or simulation."""

    def __init__(
        self,
        serial_port: Optional[str] = None,
        baudrate: int = 115200,
        http_url: Optional[str] = None,
        timeout_sec: float = 1.0,
        max_valid_cm: float = 400.0,
    ) -> None:
        self.serial_port = serial_port
        self.baudrate = int(baudrate)
        self.http_url = http_url
        self.timeout_sec = float(timeout_sec)
        self.max_valid_cm = float(max_valid_cm)
        self._serial_conn: Any = None
        self._simulated: Optional[DistanceReading] = None

    def connect_serial(self) -> None:
        if not self.serial_port:
            raise ValueError("serial_port is not configured.")
        import serial

        self._serial_conn = serial.Serial(self.serial_port, self.baudrate, timeout=self.timeout_sec)

    def close(self) -> None:
        if self._serial_conn is not None:
            try:
                self._serial_conn.close()
            except Exception:
                pass
            self._serial_conn = None

    def set_simulated(
        self,
        front_cm: Optional[float] = None,
        left_cm: Optional[float] = None,
        right_cm: Optional[float] = None,
    ) -> None:
        """Inject simulated sensor distances for testing integration without wired hardware."""
        self._simulated = DistanceReading(front_cm=front_cm, left_cm=left_cm, right_cm=right_cm)

    def _sanitize_cm(self, raw_val: Any) -> Optional[float]:
        if raw_val is None:
            return None
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return None
        if val <= 0 or val > self.max_valid_cm:
            return None
        return round(val, 1)

    def parse_json_payload(self, payload: str | dict[str, Any]) -> DistanceReading:
        """Parse JSON string or dict into a validated DistanceReading."""
        data = json.loads(payload) if isinstance(payload, str) else payload
        return DistanceReading(
            front_cm=self._sanitize_cm(data.get("front_distance")),
            left_cm=self._sanitize_cm(data.get("left_distance")),
            right_cm=self._sanitize_cm(data.get("right_distance")),
        )

    def read(self) -> Optional[DistanceReading]:
        """Read one latest measurement from simulation, HTTP Wi-Fi, or USB Serial."""
        if self._simulated is not None:
            return self._simulated

        if self.http_url:
            try:
                with urlopen(self.http_url, timeout=self.timeout_sec) as resp:
                    return self.parse_json_payload(resp.read().decode("utf-8"))
            except Exception:
                return None

        if self.serial_port:
            if self._serial_conn is None:
                self.connect_serial()
            try:
                line = self._serial_conn.readline().decode("utf-8", errors="ignore").strip()
                if line.startswith("{"):
                    return self.parse_json_payload(line)
            except Exception:
                return None

        return None
