"""Camera streaming and ESP32-CAM control module (Member 1)."""

from typing import Any

__all__ = ["ESP32CameraStream", "benchmark_camera"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from camera import stream

        return getattr(stream, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
