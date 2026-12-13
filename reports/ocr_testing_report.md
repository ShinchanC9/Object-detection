# OCR Testing and Accuracy Report (Member 3)

- **Execution Device**: `cpu`
- **OCR Engine**: EasyOCR (`en`, `kn+en`, `hi+en`)
- **Frame Selection (Task 1)**: Selected sharp frame with blur variance `1334.48`, brightness `103.11`, overall score `0.9825` (`ok`).

## 1. Scene & Document Category Results (Task 5, `auto` mode)

| Category | Sample | Mode Chosen | Char Accuracy (%) | Word Accuracy (%) | Confidence | Latency (ms) |
|---|---|---|---:|---:|---:|---:|
| Classroom number boards | `classroom_board.png` | `clahe` | 96.67 | 83.33 | 0.83 | 1600.94 |
| Department signboards | `department_signboard.png` | `clahe` | 100.0 | 100.0 | 0.8 | 1628.38 |
| College notices | `college_notice.png` | `clahe` | 98.22 | 96.55 | 0.84 | 2817.43 |
| Printed documents | `printed_document.png` | `clahe` | 100.0 | 100.0 | 0.88 | 3978.9 |
| Book pages | `book_page.png` | `clahe` | 99.55 | 100.0 | 0.9 | 4528.45 |
| Road and direction signs | `road_direction_sign.png` | `clahe` | 100.0 | 100.0 | 0.87 | 2351.75 |

### Extracted Text Comparison

- **Classroom number boards** (`classroom_board.png`):
  - Expected: `ROOM CS-204. AI & ROBOTICS LAB`
  - Extracted: `ROOM CS-204. Al & ROBOTICS LAB`
- **Department signboards** (`department_signboard.png`):
  - Expected: `COMPUTER SCIENCE DEPARTMENT. SECOND FLOOR - BLOCK B`
  - Extracted: `COMPUTER SCIENCE DEPARTMENT. SECOND FLOOR - BLOCK B`
- **College notices** (`college_notice.png`):
  - Expected: `COLLEGE NOTICE. Final Year Project Review is scheduled on 18 December at 10:30 AM in Seminar Hall. All team members must bring their modules and printed project reports.`
  - Extracted: `COLLEGE NOTICE. Final Year Project Review is scheduled on 18 December at 10.30 AM in Seminar Hall: AIl team members must bring their modules and printed project reports.`
- **Printed documents** (`printed_document.png`):
  - Expected: `Smart Spectacles User Guide. Press the capture button on the frame to read nearby signs, room numbers, and printed pages. Keep the camera steady for two seconds while the system extracts text and speaks clearly.`
  - Extracted: `Smart Spectacles User Guide. Press the capture button on the frame to read nearby signs, room numbers, and printed pages. Keep the camera steady for two seconds while the system extracts text and speaks clearly.`
- **Book pages** (`book_page.png`):
  - Expected: `Chapter 4: Assistive Vision Systems. Assistive technology helps visually impaired people navigate unfamiliar indoor spaces safely. Optical character recognition converts printed signs and labels into clear spoken guidance.`
  - Extracted: `Chapter 4: Assistive Vision Systems. Assistive technology helps visually impaired people navigate unfamiliar indoor spaces safely. Optical character recognition converts printed signs and labels into clear spoken guidance:`
- **Road and direction signs** (`road_direction_sign.png`):
  - Expected: `CENTRAL LIBRARY 150m. MAIN GATE EXIT`
  - Extracted: `CENTRAL LIBRARY 150m. MAIN GATE EXIT`

## 2. Preprocessing Pipeline Comparison (Task 2)

| Preprocessing Mode | Avg Char Accuracy (%) | Avg Word Accuracy (%) | Avg Confidence | Avg Latency (ms) |
|---|---:|---:|---:|---:|
| `raw` | 99.25 | 97.22 | 0.888 | 3265.8 |
| `grayscale` | 99.15 | 96.65 | 0.83 | 2810.1 |
| `clahe` | 99.07 | 96.65 | 0.853 | 2219.1 |
| `sharpen` | 99.15 | 96.65 | 0.842 | 2834.0 |
| `document` | 99.07 | 96.65 | 0.81 | 3843.2 |
| `adaptive_thresh` | 88.45 | 53.13 | 0.782 | 3234.1 |
| `otsu` | 98.28 | 95.79 | 0.79 | 2248.0 |
| `auto` | 99.07 | 96.65 | 0.853 | 3110.0 |

## 3. Multilingual Support Evaluation (Task 6)

| Language | Status | Expected | Extracted | Char Accuracy (%) | Confidence | Latency (ms) |
|---|---|---|---|---:|---:|---:|
| `kn,en` | ok | `ಗಣಕಯಂತ್ರ ವಿಭಾಗ` | `ಗಣಕಯಂತರ ವಿಭಾಗ` | 92.86 | 0.8 | 14640.31 |
| `hi,en` | ok | `पुस्तकालय कक्ष 102` | `पुस्तकालय ककष १०२` | 77.78 | 0.82 | 131940.89 |

## 4. Alternative OCR Models & Language Notes

- **EasyOCR**: Out-of-the-box support for English (`en`), Kannada (`kn`, paired with `en`), Hindi/Devanagari (`hi`, paired with `en`), Tamil (`ta`), Telugu (`te`), and 80+ languages.
- **PaddleOCR (Alternative)**: Well-suited as a drop-in fallback when higher printed-document throughput or specialized multilingual recognition (e.g., dense Kannada/Devanagari paragraphs) is needed.
- **Voice Module Integration Contract (Deliverable 8)**: `TextReader.read_text(frame)` returns `{"text": str, "confidence": float}` directly matching Section 6 of the project specification.
