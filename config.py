"""Common configuration settings for the SmartSpectacles project (Member 3 OCR)."""

from pathlib import Path
import os

# Project paths (kept on D: drive)
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("SMARTSPECTACLES_MODELS_DIR", PROJECT_ROOT / "models"))
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "tests" / "sample_images"

# Ensure EasyOCR & PyTorch store downloaded weights on D: drive
os.environ.setdefault("EASYOCR_MODULE_PATH", str(MODELS_DIR))
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))

# Camera / Member 1 integration settings
CAMERA_STREAM_URL = os.environ.get("ESP32_STREAM_URL", "http://192.168.4.1:81/stream")
CAMERA_TIMEOUT_SEC = 5.0

# Frame selection thresholds (Task 1)
MIN_BLUR_VARIANCE = 35.0
MIN_BRIGHTNESS = 25.0
MAX_BRIGHTNESS = 240.0

# Preprocessing defaults (Task 2)
OCR_TARGET_MIN_DIM = 640
OCR_TARGET_MAX_DIM = 1600
DEFAULT_PREPROCESS_MODE = "auto"

# EasyOCR defaults (Task 3 & Task 6)
DEFAULT_LANGUAGES = ["en"]
MIN_CONFIDENCE_THRESHOLD = 0.25
USE_GPU_IF_AVAILABLE = True

# Text processing defaults (Task 4)
LINE_GROUP_Y_RATIO = 0.55
