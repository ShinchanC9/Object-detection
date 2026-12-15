"""Audio & Text-to-Speech module for AI Smart Spectacles (Member 4)."""

from typing import Any

__all__ = ["AlertPriority", "VoiceAssistant"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from audio import speech

        return getattr(speech, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
