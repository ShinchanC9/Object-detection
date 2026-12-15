"""Object Detection & Tracking module for AI Smart Spectacles (Member 2)."""

from typing import Any

__all__ = [
    "BoxStabilizer",
    "ObjectDetector",
    "TrackAnnouncementFilter",
    "benchmark_detector",
    "detect_objects",
    "train_custom_model",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from detection import object_detection

        return getattr(object_detection, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
