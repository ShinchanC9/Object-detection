# SmartSpectacles — Member 3: OCR & Text Recognition

OCR module for the **AI Smart Spectacles** project. Captures/selects sharp frames, preprocesses images, extracts and cleans text using EasyOCR, and outputs structured JSON for Member 4's text-to-speech module.

## Project Structure

```text
SmartSpectacles/
├── ocr/
│   ├── __init__.py
│   └── text_reader.py        # Frame selection, preprocessing, EasyOCR, text cleaning & voice API
├── tests/
│   ├── run_demos.py          # Sample generator, Signboard/Document demos & accuracy report
│   └── test_ocr_module.py    # Unit and end-to-end tests
├── reports/
│   └── ocr_testing_report.md # OCR testing & accuracy report
├── requirements.txt
└── README.md
```

## Integration API (Member 4)

```python
from ocr.text_reader import TextReader, extract_text

reader = TextReader(languages=["en"])
result = reader.read_text(frame)
# -> {"text": "Computer Science Department", "confidence": 0.85}

# Or one-line helper:
result = extract_text(frame)
```

For multi-language support (e.g. Kannada + English):

```python
reader = TextReader(languages=["kn", "en"])
```

## Quick Run

```powershell
# Run tests
D:\SmartSpectacles\.venv\Scripts\python.exe D:\SmartSpectacles\tests\test_ocr_module.py -v

# Run signboard demo, printed document demo, and regenerate accuracy report
D:\SmartSpectacles\.venv\Scripts\python.exe D:\SmartSpectacles\tests\run_demos.py --mode all
```
