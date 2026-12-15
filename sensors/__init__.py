"""VL53L0X / VL53L1X Time-of-Flight distance sensor module (Member 1)."""

from typing import Any

__all__ = ["DistanceReading", "ToFSensorReader"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from sensors import tof_sensor

        return getattr(tof_sensor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
