# SmartSpectacles — AI Smart Spectacles

| Member | Module | Folder |
|---|---|---|
| 1 | Camera streaming (ESP32-CAM) | consumed by `integration/camera.py` |
| 2 | Object detection | plugged in via `integration/detector.py` |
| 3 | OCR & text recognition | `ocr/` |
| 4 | Text-to-speech, alerts & system integration | `voice/`, `integration/` ([jump](#member-4-text-to-speech--system-integration)) |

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
└── announcer.py        # Task 2: spoken sentences for objects, obstacles, OCR text, status, warnings
integration\
├── main.py             # Task 5: central application (python -m integration.main)
├── camera.py           # Member 1: threaded ESP32-CAM / webcam reader with auto-reconnect
├── detector.py         # Member 2: adapter that loads their detector and normalizes its output
├── distance_sensor.py  # PySerial reader (ESP32/Arduino), auto-reconnect, hardware "read" button
└── ocr_service.py      # Member 3: background OCR on request
demos\
├── tts_test.py             # Task 1: pronunciation & latency test on the real voice
└── evaluate_integration.py # Task 6: system test scenarios -> reports\integration_test_report.md
tests\
├── test_voice_alerts.py    # priority, duplicates, preemption, formatting
└── test_integration.py     # parsers, adapters, full simulated system, disconnections
```

## Running

```powershell
pip install -r requirements.txt

# No hardware at all: simulated camera, sensor and detector
python -m integration.main --camera sim --sensor sim --detector sim

# Real spectacles: ESP32-CAM stream + distance sensor on COM3
python -m integration.main --camera http://192.168.4.1:81/stream --sensor COM3

# Laptop webcam, headless, 60 s, with event log and summary report
python -m integration.main --camera 0 --sensor none --no-display --duration 60 --log reports/run.jsonl --report reports/run.json
```

Keys: **r** = read text (OCR), **q** = quit. If the ESP32 sends a line `OCR` over serial (for example from a push button), it also triggers text reading.

## Alert priorities (Task 3)

| Priority | Examples | Behaviour |
|---|---|---|
| CRITICAL | "Stop. Obstacle, 40 centimetres." (< 60 cm) | Interrupts anything, spoken faster (250 wpm) |
| HIGH | "Obstacle ahead, 1.2 metres.", "Car on your right.", "Camera disconnected." | Interrupts objects/status, waits for OCR text |
| NORMAL | "Person ahead, 2 metres. Two chairs on your left.", OCR text | Objects dropped if > 4 s old; OCR text never dropped and resumes after interruptions |
| LOW | "Camera connected.", "Reading text. Hold still." | Spoken when nothing more important is waiting |

- **Duplicate prevention:** the same object or position is repeated only after 8 s. The same obstacle level is repeated after 3 s (danger persists). Status messages are repeated after 15 s.
- **No pile-up:** objects in one frame become a single sentence (3 closest). A newer frame's sentence replaces an unspoken older one, and the queue is bounded.
- All thresholds are in `config.py` (Member 4 section) and can be overridden with environment variables (`SMARTSPECTACLES_TTS_RATE`, `SMARTSPECTACLES_SERIAL_PORT`, ...).

## Interfaces expected from other members

- **Member 1 (camera):** an MJPEG/HTTP stream URL that `cv2.VideoCapture` can open (default `http://192.168.4.1:81/stream`).
- **Member 2 (object detection):** a class with `detect(frame)`, placed at `detection/object_detector.py` → `ObjectDetector` (auto-detected), or passed as `--detector package.module:ClassName`. Preferred output: `[{"label": "person", "confidence": 0.91, "bbox": [x1, y1, x2, y2]}]`. YOLO-style `name/conf/xyxy` and `(label, conf, bbox)` tuples are also accepted. Without it, `pip install ultralytics` enables YOLOv8n as a fallback.
- **Member 3 (OCR):** used as documented above (`TextReader.select_suitable_frame` + `read_text`).
- **Distance sensor firmware:** one reading per line at 115200 baud, in cm: `85`, `D:85`, `{"distance_cm": 85}` (`mm`/`m` units accepted). `0` / negative values are treated as sensor errors.

## Testing (Task 6)

```powershell
python -m pytest tests/test_voice_alerts.py tests/test_integration.py -v   # 39 tests, no hardware needed
python demos/tts_test.py --volume 0.5                                     # real voice latency -> reports/tts_latency.json
python demos/evaluate_integration.py --duration 300                       # -> reports/integration_test_report.md
```

Note: pyttsx3 2.99 on Windows only speaks the first utterance when `runAndWait()` is reused, and `started-word` callbacks don't fire. `tts_engine.py` therefore drives the engine with `startLoop(False)` + `iterate()`, which also makes interrupting speech fast (≈40 ms).
