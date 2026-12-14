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

# ---------------------------------------------------------------------------
# Member 4: Text-to-Speech, alerts & system integration
# ---------------------------------------------------------------------------

# Speech engine (Task 1)
TTS_RATE = int(os.environ.get("SMARTSPECTACLES_TTS_RATE", 190))  # words per minute
# CRITICAL alerts are spoken faster: SAPI5 pads each utterance with ~1 s of silence at
# normal rates, and every fraction of a second counts before a collision.
TTS_URGENT_RATE = int(os.environ.get("SMARTSPECTACLES_TTS_URGENT_RATE", 250))
TTS_VOLUME = float(os.environ.get("SMARTSPECTACLES_TTS_VOLUME", 1.0))  # 0.0 - 1.0
TTS_VOICE = os.environ.get("SMARTSPECTACLES_TTS_VOICE")  # substring of a voice name, None = default

# Alert management (Task 3): seconds before the same message may be repeated
ALERT_COOLDOWN_SEC = {
    "obstacle": 3.0,  # danger persists, so re-warn fairly often
    "object": 8.0,
    "warning": 10.0,
    "status": 15.0,
    "text": 0.0,  # OCR is user-requested: always read it
}
# Seconds after which an unspoken message is outdated and dropped (None = never)
ALERT_TTL_SEC = {
    "obstacle": 1.5,
    "object": 4.0,
    "warning": 10.0,
    "status": 20.0,
    "text": None,
}
ALERT_MAX_QUEUE = 20

# Low-latency audio (beeps + pre-rendered phrase clips, needs `sounddevice`)
AUDIO_SAMPLE_RATE = 22050  # SAPI5 renders at this rate
PHRASE_CACHE_DIR = PROJECT_ROOT / ".cache" / "phrases"  # rendered once, reused every run
CLIP_MAX_PAUSE_SEC = 0.15  # pauses inside a pre-rendered clip are shortened to this
BEEP_VOLUME = 0.35

# Distance sensors (Member 1: VL53L0X time-of-flight, front/left/right, over serial)
SERIAL_PORT = os.environ.get("SMARTSPECTACLES_SERIAL_PORT", "COM3")
SERIAL_BAUDRATE = int(os.environ.get("SMARTSPECTACLES_SERIAL_BAUD", 115200))
SENSOR_STALE_SEC = 2.0  # no reading for this long -> sensor considered lost
DISTANCE_CRITICAL_CM = 60.0  # front: "Stop" alert + fast beeping
DISTANCE_WARNING_CM = 120.0  # front: "Obstacle ahead" alert + slow beeping
SIDE_WARNING_CM = 50.0  # left/right: only close obstacles matter (they don't block the path)
DISTANCE_MAX_VALID_CM = 200.0  # VL53L0X is unreliable beyond ~2 m
SENSOR_OUT_OF_RANGE_CM = 819.0  # VL53L0X reports 8190/8191 mm when nothing is in range

# Object detection (Member 2 integration: YOLOv8n + ByteTrack)
DETECTION_INTERVAL_SEC = 0.0  # 0 = run on every new camera frame (GPU); raise on slow CPUs
YOLO_IMGSZ = 416  # smaller input = faster; ESP32-CAM frames are only 320-640 px wide
DETECTION_MIN_CONFIDENCE = 0.5
HAZARD_LABELS = {"car", "bus", "truck", "motorcycle", "motorbike", "bicycle", "train"}
CLOSE_OBJECT_AREA_RATIO = 0.30  # bbox covering >30% of frame = very close

# Camera reconnection (Member 1 integration)
CAMERA_RECONNECT_DELAY_SEC = 2.0
CAMERA_STALE_SEC = 3.0
