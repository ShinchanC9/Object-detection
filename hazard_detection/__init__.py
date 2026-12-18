"""Hazard detection for the AI Smart Spectacles: stairs, potholes, doors and poles.

COCO-pretrained YOLOv8n cannot see these; this package builds a dataset from openly
licensed sources, fine-tunes YOLOv8n on it and wraps the result for the live app.
"""

from hazard_detection.classes import CLASS_NAMES, spoken_label
from hazard_detection.detector import DEFAULT_MODEL_PATH, HazardDetector

__all__ = ["CLASS_NAMES", "DEFAULT_MODEL_PATH", "HazardDetector", "spoken_label"]
