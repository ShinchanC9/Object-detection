# SmartSpectacles — AI Smart Spectacles

| Member | Module | Folder |
|---|---|---|
| 1 | ESP32-CAM GC2145 firmware, camera stream, ToF sensors | `firmware/esp32/`, `camera/`, `sensors/` |
| 2 | Object detection (YOLOv8n + ByteTrack) | `detection/` (used by the app), `computer_vision/` (standalone demo, [README](computer_vision/README.md)) |
| 3 | OCR & text recognition | `ocr/` |
| 4 | Text-to-speech, alerts & system integration | `voice/`, `integration/` ([jump](#member-4-text-to-speech--system-integration)) |
| AI add-ons | Hazard model, AI distance estimation | `hazard_detection/`, `depth/` |

# Member 3: OCR & Text Recognition

Optical Character Recognition (OCR) module for the **AI Smart Spectacles** project, designed to read signboards, classroom numbers, college notices, printed documents, book pages, and road/direction signs and deliver clean, voice-ready text to Member 4's text-to-speech and integration module.

## Folder Structure

```text
D:\SmartSpectacles\
├── ocr\
│   ├── __init__.py
│   ├── preprocessing.py      # Task 1 (frame quality & selection) + Task 2 (preprocessing)
│   ├── text_processing.py    # Task 4 (cleaning, reading-order grouping, voice formatting)
│   └── text_reader.py        # Task 3 & 6 (EasyOCR engine, auto-fallback, Member 4 API)
├── demos\
│   ├── demo_signboard.py     # Deliverable 5: Signboard recognition demo
│   ├── demo_document.py      # Deliverable 6: Printed document reading demo
│   └── evaluate_ocr.py       # Task 5 & 6 evaluation + Deliverable 7 report generator
├── tests\
│   ├── generate_samples.py   # Sample generator for all 6 Task 5 scene categories + Indic text
│   ├── test_ocr_module.py    # Pytest suite
│   └── sample_images\
├── reports\
│   └── ocr_testing_report.md # Deliverable 7: OCR testing & accuracy report
├── models\                   # Pretrained EasyOCR models stored on D: drive
├── config.py                 # Common module configuration
├── requirements.txt
└── README.md
```

## Integration Interface (Deliverable 8)

Member 4's integration module (`integration/main.py`) can call either the stateful `TextReader` class or the convenience `extract_text()` helper. Both return the exact JSON-serializable structure agreed in Section 6:

```python
from ocr.text_reader import TextReader, extract_text

# Option A: Stateful reader (recommended for continuous camera loop)
reader = TextReader(languages=["en"])
result = reader.read_text(frame)
# -> {"text": "Computer Science Department", "confidence": 0.94}

# Option B: Detailed diagnostics (bounding boxes, lines, latency, frame quality)
detailed = reader.read_text_detailed(frame)

# Option C: One-line helper
result = extract_text(frame)
```

### Selecting the Best Frame from Camera Burst (Task 1)

```python
best_frame, quality = reader.select_suitable_frame(frames)
result = reader.read_text(best_frame)
```

Or directly from Member 1's ESP32-CAM HTTP stream:

```python
frame, quality = reader.capture_from_stream("http://192.168.4.1:81/stream")
result = reader.read_text(frame)
```

## Running Tests & Demonstrations (on D: Drive)

```powershell
# Run automated tests
D:\SmartSpectacles\.venv\Scripts\python.exe -m pytest D:\SmartSpectacles\tests\test_ocr_module.py -v

# Run signboard recognition demo
D:\SmartSpectacles\.venv\Scripts\python.exe D:\SmartSpectacles\demos\demo_signboard.py

# Run printed document reading demo
D:\SmartSpectacles\.venv\Scripts\python.exe D:\SmartSpectacles\demos\demo_document.py

# Run full Task 5 & Task 6 evaluation and regenerate reports\ocr_testing_report.md
D:\SmartSpectacles\.venv\Scripts\python.exe D:\SmartSpectacles\demos\evaluate_ocr.py
```

## Language Support (Task 6)

- **Default**: English (`["en"]`)
- **Kannada + English**: `TextReader(languages=["kn", "en"])`
- **Hindi + English**: `TextReader(languages=["hi", "en"])`
- All EasyOCR weights are stored locally in `D:\SmartSpectacles\models\`.

---

# Member 4: Text-to-Speech & System Integration

Voice assistance plus the central program that connects the camera, object detection, OCR and distance sensor.

```text
voice\
├── tts_engine.py       # Task 1: pyttsx3 engine on its own thread (rate, volume, voice, interrupt) + console fallback
├── alert_manager.py    # Task 3: priority queue, duplicate suppression, stale-message expiry, preemption
├── announcer.py        # Task 2: spoken sentences for objects, obstacles, OCR text, status, warnings
├── audio_output.py     # low-latency mixer (sounddevice, WASAPI): speech clips + beeps play together
├── phrase_cache.py     # fixed warnings pre-rendered once to WAV, silence trimmed, played from memory
└── earcons.py          # proximity beeps (parking-sensor style), panned left/right
integration\
├── main.py             # Task 5: central application (python app.py  or  python -m integration.main)
├── camera.py           # wraps Member 1's camera/stream.py (ESP32-CAM auto-find, /capture stills) or a webcam
├── detector.py         # loads Member 2's ObjectDetector.detect_detailed (bbox, direction, approaching)
├── distance_sensor.py  # VL53L0X x3 over USB serial or Wi-Fi (http), auto-reconnect, hardware "read" button
└── ocr_service.py      # Member 3: background OCR on a hi-res still; large-board (2x2 tiles) mode
audio\speech.py         # VoiceAssistant API kept for app.py / tests, now backed by voice/ (interruptible)
app.py                  # launcher: live mode -> integration.main; --image / --pdf / --test tools
demos\
├── tts_test.py             # Task 1: pronunciation & latency test on the real voice
└── evaluate_integration.py # Task 6: system test scenarios -> reports\integration_test_report.md
tests\
├── test_voice_alerts.py    # priority, duplicates, preemption, formatting, directions, track IDs
├── test_integration.py     # parsers, adapters, full simulated system, disconnections
├── test_full_project.py    # modes/keys, voice mute, OCR stills & large boards, detect_detailed, HTTP sensor, HUD
└── test_audio_latency.py   # silence trimming, phrase cache, beeps, clip playback
```

## Running

```powershell
pip install -r requirements.txt
# GPU (CUDA) PyTorch for YOLO + EasyOCR, install before the line above:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# EasyOCR pulls in opencv-python-headless, which disables the preview window. Afterwards run:
# pip uninstall -y opencv-python-headless; pip install --force-reinstall --no-deps opencv-python

# Whole system: finds the ESP32-CAM (Wi-Fi "SmartSpectacles-CAM", spectacles.local, ...),
# else the laptop webcam; Member 2's detector; Member 3's OCR; voice + beeps
python app.py
python app.py --tof-port COM5          # + VL53L0X sensors over USB serial
python app.py --tof-url http://192.168.4.1/distance   # + sensors over Wi-Fi
python app.py --webcam --cam-only --no-voice

# Same app with every option
python -m integration.main --camera auto --sensor COM3 --conf 0.35 --imgsz 320

# No hardware at all: simulated camera, sensor and detector
python -m integration.main --camera sim --sensor sim --detector sim

# Laptop webcam, headless, 60 s, with event log and summary report
python -m integration.main --camera 0 --sensor none --no-display --duration 60 --log reports/run.jsonl --report reports/run.json
```

Keys (window, or type + Enter in the console with `--no-display`):

| Key | Action |
|---|---|
| `1` / `2` | camera only (detection paused, sensor warnings continue) / detection |
| `space`, `3`, `r` | read text (hi-res `/capture` still from the ESP32-CAM) |
| `l` | read a large board (2x2 tiles) |
| `a` | auto-read text every 4 s |
| `v` | voice on/off: off keeps critical warnings, requested text and beeps |
| `q` / `Esc` | quit |

If the ESP32 sends a line `OCR` over serial (for example from a push button), it also triggers text reading.
Options: `--no-beeps`, `--no-clips` (speak everything live), `--detector yolo` (YOLOv8n + ByteTrack fallback).

## AI add-ons: hazards and distances

Two extra models run after Member 2's detector on every frame. Both are optional and load in the background. If one is missing or fails, only that feature is switched off, and the reason is shown under `"ai"` in the run summary.

| Add-on | Folder | What the user hears | Cost per frame (RTX 3050) |
|---|---|---|---|
| Hazard model (YOLOv8n fine-tuned on stairs, potholes, ...) | `hazard_detection/` | "Stairs ahead, about 2.5 metres." (urgent, like vehicles) | see `hazard_detection/README.md` |
| AI distance (Depth Anything V2 Metric Indoor Small) | `depth/` | every object gets "about N metres" (half-metre steps; "less than 1 metre"; nothing beyond 6 m) | ~36 ms (FP16, 518 px) |

- **Which distance is spoken:** the ToF sensor is used for objects straight ahead whenever it has a reading. The AI estimate is used everywhere else.
- **Calibration:** each front ToF reading within 2 m recalibrates the AI depth scale. Uncalibrated estimates can be off by tens of percent; see `depth/README.md`.
- **On screen:** hazard boxes are orange, objects that are getting closer are red, and each label shows its distance (`person #3 0.91 2.4m`).
- **Options:** `--hazards auto|none|<weights.pt>`, `--depth auto|none|indoor|outdoor|<hub id>`; `python app.py --no-ai` turns both off.
- **First run:** the depth model is downloaded once (~95 MB) into `.cache/huggingface`.

## ESP32 firmware: distance sensors and touch trigger

`firmware/esp32/` (Member 1's sketch) reads **2× VL53L0X** distance sensors:
- **Pins:** SDA = GPIO 14, SCL = GPIO 15, sensor B XSHUT = GPIO 13.
- **Outputs:** JSON lines over USB serial (`python app.py --tof-port COM5`), and the same JSON at `http://192.168.4.1/distance` (`--tof-url`).
- **Read-text trigger:** a bare jumper wire on **GPIO 2** acts as a touch button and reads text without a push button.

Wiring, upload steps and how to test each sensor are in [firmware/esp32/README.md](firmware/esp32/README.md).

## Alert priorities (Task 3)

| Priority | Examples | Behaviour |
|---|---|---|
| CRITICAL | "Stop. Obstacle, 40 centimetres." (front < 60 cm) | Interrupts anything, spoken faster (250 wpm) |
| HIGH | "Obstacle ahead, 1.2 metres." (front < 120 cm), "Obstacle on your left, 30 centimetres." (side < 50 cm), "Car on your right.", "Camera disconnected." | Interrupts objects/status, waits for OCR text |
| NORMAL | "Person ahead, 2 metres. Two chairs on your left.", OCR text | Objects dropped if > 4 s old; OCR text never dropped and resumes after interruptions |
| LOW | "Camera connected.", "Reading text. Hold still." | Spoken when nothing more important is waiting |

- **Duplicate prevention:** with ByteTrack IDs, a tracked object is announced once while it stays tracked, even if it moves across the view. Without IDs, the same object/position is repeated only after 8 s. Each obstacle direction and level is repeated after 3 s (danger persists). Status messages are repeated after 15 s.
- **No pile-up:** objects in one frame become a single sentence (3 closest). A newer frame's sentence replaces an unspoken older one, and the queue is bounded.
- All thresholds are in `config.py` (Member 4 section) and can be overridden with environment variables (`SMARTSPECTACLES_TTS_RATE`, `SMARTSPECTACLES_SERIAL_PORT`, ...).

## Interfaces expected from other members (team spec formats)

- **Member 1, camera:** an MJPEG/HTTP stream URL that `cv2.VideoCapture` can open (default `http://192.168.4.1:81/stream`).
- **Member 1, VL53L0X sensors:** one JSON line per reading at 115200 baud, in cm:
  `{"front_distance": 65, "left_distance": 110, "right_distance": 90}`. Also accepted: `F:65,L:110,R:90`, or a single number (front).
  8190/8191 (out of range) = clear; `0`/negative = sensor error (ignored).
- **Member 2, object detection:** `detect(frame)` in `detection/object_detection.py` (class `ObjectDetector`, or a function `detect_objects` / `detect`) is auto-detected; or pass `--detector package.module:Name`.
  The spec format `[{"object": "person", "confidence": 0.91, "track_id": 1}]` works. **Please also include `"bbox": [x1, y1, x2, y2]`.** Without it, objects can only be announced as "ahead", not "on your left/right".
- **Member 3, OCR:** `TextReader.read_text(frame, preprocess_mode=...)`. The app uses one `clahe` pass and falls back to `auto` only if no text is found.

## Latency (Task 6)

Where the time goes, and what the app does about it:

| Path | Measure | Result on this laptop |
|---|---|---|
| Obstacle → **beep** | beep fires on the sensor reading itself; WASAPI output | ~20 ms + 22 ms audio latency |
| Obstacle → **spoken warning starts** | pre-rendered clip, priority queue, preemption | 93 ms median (real audio run) |
| Critical warning length | clip with SAPI padding removed, 250 wpm | 3.16 s → **1.69 s** |
| Object → announcement | detection on every new frame (was every 0.5 s), YOLO `imgsz=416`, FP16 on CUDA | 0.28 s median (simulated detector) |
| OCR | one CLAHE pass instead of up to 3; EasyOCR uses CUDA if available | ~3× faster when the first pass succeeds |

### Before vs after (latency optimization)

Measured on the same laptop (Windows 11, Realtek headphones, Microsoft David voice). The real-audio rows come from `demos/tts_test.py` and a 20 s run of `integration.main` on simulated hardware.

| Metric | Before | After | Change |
|---|---:|---:|---|
| Obstacle → first audio cue | ~1 s (speech only) | **~40 ms** (beep) | new: parking-sensor beeps |
| Sensor reading → spoken warning starts | ~1 s (SAPI start padding) | **93 ms** median | pre-rendered clips |
| "Stop. Obstacle, 40 centimetres." duration | 3.16 s (live SAPI) | **1.69 s** (clip) | −47% |
| "Obstacle ahead, 1.2 metres." duration | 2.76 s | **2.02 s** | −27% |
| "Camera connected." duration | 1.52 s | **0.81 s** | −47% |
| "Distance sensor not responding. Walk carefully." | 3.47 s | **2.34 s** | −33% |
| Audio output latency | 93 ms (MME) | **22 ms** (WASAPI) | −76% |
| Object detection frequency | every 0.5 s (0–500 ms waiting) | **every new frame** | up to −500 ms |
| Detection runs in a 60 s test | 118 | **591** | 5× |
| OCR passes per request | up to 3 (`auto`) | **1** (`clahe`), `auto` only as fallback | up to 3× faster |
| Obstacle directions handled | front only | **front, left, right** | VL53L0X × 3 |
| Repeat announcements of a moving, tracked person | repeated per position | **once** (ByteTrack ID) | fewer interruptions |

Re-measure with `python demos/tts_test.py` (real voice) and `python demos/evaluate_integration.py` (pipeline).
The pre-rendered phrases (34) are generated on first start in about 0.5 s and stored in `.cache/phrases/`.

### Recommendations for Member 1 (firmware), the biggest remaining delays

- **GC2145 has no hardware JPEG encoder**: frames are compressed in software. Stream **QVGA (320×240)** for detection, and add a `/capture` endpoint with a larger still for OCR.
- `WiFi.setSleep(false)`: Wi-Fi power-save adds 100+ ms spikes. Join the laptop's hotspot on a fixed channel.
- Camera config: `fb_count = 2`, `grab_mode = CAMERA_GRAB_LATEST` (always send the newest frame).
- VL53L0X: continuous mode with a **20 ms timing budget** and a median of 3 samples at most (longer filters add lag). Send one JSON line per reading over USB serial (or UDP if wireless), not HTTP polling.

## Testing (Task 6)

```powershell
python -m pytest tests/test_voice_alerts.py tests/test_integration.py tests/test_audio_latency.py -v   # 53 tests, no hardware needed
python demos/tts_test.py --volume 0.5                                     # real voice latency -> reports/tts_latency.json
python demos/evaluate_integration.py --duration 300                       # -> reports/integration_test_report.md
```

Note: pyttsx3 2.99 on Windows only speaks the first utterance when `runAndWait()` is reused, and `started-word` callbacks don't fire. `tts_engine.py` therefore drives the engine with `startLoop(False)` + `iterate()`, which also makes interrupting speech fast (≈40 ms).
