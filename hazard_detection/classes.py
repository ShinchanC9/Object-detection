"""Unified hazard class list shared by the dataset builder, trainer and detector."""

from __future__ import annotations

# Index order is the YOLO class id order in the trained model and data.yaml.
CLASS_NAMES: list[str] = ["stairs", "pothole", "door", "pole"]

# Raw dataset / model label -> human-friendly spoken word.
SPOKEN_LABELS: dict[str, str] = {
    "stairs": "stairs",
    "staircase": "stairs",
    "pothole": "pothole",
    "door": "door",
    "pole": "pole",
    "electrical pole": "pole",
}


def spoken_label(raw: str) -> str:
    """Return the spoken word for a raw class name (falls back to the cleaned name)."""
    key = raw.strip().lower().replace("_", " ")
    return SPOKEN_LABELS.get(key, key)
