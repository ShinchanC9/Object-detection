# SmartSpectacles — Member 3: OCR & Text Recognition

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
