"""Task 6: final system testing for the integrated application (Member 4).

Runs repeatable scenarios on simulated hardware, with speech timed like real
speech, and writes reports/integration_test_report.md:

  1. Continuous operation:  the full app (camera + detector + sensor + OCR) for N seconds
  2. Simultaneous detections: a burst of many alerts at once (ordering, no missed criticals)
  3. Urgent alert during OCR: obstacle warning cuts into long text that is being read
  4. Duplicate prevention:   the same object seen in every frame for 10 s
  5. Disconnections:         missing camera and missing serial port

Usage:
    python demos/evaluate_integration.py               # 60 s continuous run
    python demos/evaluate_integration.py --duration 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import REPORTS_DIR, TTS_RATE  # noqa: E402
from integration.main import SmartSpectaclesApp  # noqa: E402
from voice.alert_manager import AlertManager, Priority  # noqa: E402
from voice.announcer import Announcer  # noqa: E402
from voice.tts_engine import ConsoleEngine  # noqa: E402


class FakeOCRReader:
    def select_suitable_frame(self, frames):
        return frames[-1], None

    def read_text(self, frame, preprocess_mode="auto"):
        time.sleep(2.5)  # typical EasyOCR CPU latency from Member 3's report
        return {"text": "Final Year Project Review is scheduled on 18 December at 10:30 AM in Seminar Hall.",
                "confidence": 0.84}


def timed_engine() -> ConsoleEngine:
    return ConsoleEngine(rate=TTS_RATE, simulate_duration=True, printer=None)


def scenario_continuous(duration: float) -> dict:
    engine = timed_engine()
    app = SmartSpectaclesApp(camera_source="sim", sensor="sim", detector="sim", engine=engine,
                             display=False, ocr_reader=FakeOCRReader())
    app.start()
    t_end = time.monotonic() + duration
    next_ocr = time.monotonic() + 5
    ocr_requests = 0
    def texts_read() -> int:
        return sum(1 for t in engine.spoken if t.startswith("Final Year Project"))

    while time.monotonic() < t_end:
        if time.monotonic() >= next_ocr:
            ocr_requests += app.request_ocr()
            next_ocr += 20
        time.sleep(0.1)
    # let any text still being read finish (system keeps running meanwhile), max 30 s
    finish_by = time.monotonic() + 30
    while texts_read() < ocr_requests and time.monotonic() < finish_by:
        time.sleep(0.1)
    app.run(duration=0)
    s = app.summary()
    s["ocr_requests"] = ocr_requests
    s["ocr_texts_read"] = texts_read()
    s["critical_spoken"] = sum(1 for t in engine.spoken if t.startswith("Stop."))
    s["passed"] = (not s["errors"] and s["critical_spoken"] > 0
                   and (s["queue_wait_sec"]["by_priority_max"].get("CRITICAL", 9) < 0.5)
                   and s["ocr_texts_read"] == ocr_requests)
    return s


def scenario_simultaneous() -> dict:
    engine = timed_engine()
    mgr = AlertManager(engine)
    ann = Announcer(mgr)
    detections = [
        {"label": "person", "confidence": 0.9, "bbox": [280, 80, 360, 470]},
        {"label": "person", "confidence": 0.8, "bbox": [20, 80, 90, 470]},
        {"label": "chair", "confidence": 0.8, "bbox": [500, 250, 600, 470]},
        {"label": "bicycle", "confidence": 0.75, "bbox": [400, 200, 520, 420]},
        {"label": "door", "confidence": 0.7, "bbox": [100, 20, 200, 470]},
        {"label": "bottle", "confidence": 0.6, "bbox": [300, 300, 320, 340]},
    ]
    ann.announce_status("camera_connected")
    ann.announce_objects(detections, 640, 480)
    ann.announce_distance(45)
    ann.announce_text({"text": "EXIT", "confidence": 0.9})
    while mgr.process_next() is not None:
        pass
    order = list(engine.spoken)
    passed = order[0].startswith("Stop.") and order[-1] == "Camera connected." and "EXIT" in order
    return {"spoken_order": order, "stats": mgr.stats, "passed": passed}


def scenario_urgent_during_ocr() -> dict:
    engine = timed_engine()
    mgr = AlertManager(engine).start()
    ann = Announcer(mgr)
    ann.announce_text({"text": "Final Year Project Review is scheduled on 18 December at 10:30 AM in Seminar Hall. "
                       "All team members must bring their modules and printed project reports.",
                       "confidence": 0.9})
    time.sleep(1.0)
    ann.announce_distance(40)
    time.sleep(0.05)
    mgr.stop(drain_timeout=20)
    crit_wait = next(w for a, w in mgr.latencies if a.priority == Priority.CRITICAL)
    resumed = len(engine.spoken) == 2 and engine.spoken[0].startswith("Stop.")
    return {"critical_wait_ms": round(crit_wait * 1000), "ocr_interrupted": len(engine.interrupted) == 1,
            "ocr_resumed_after_warning": resumed, "passed": crit_wait < 0.3 and resumed}


def scenario_duplicates() -> dict:
    engine = timed_engine()
    mgr = AlertManager(engine).start()
    ann = Announcer(mgr)
    frames = 0
    t_end = time.monotonic() + 10
    while time.monotonic() < t_end:  # same person at 2 fps for 10 s
        ann.announce_objects([{"label": "person", "confidence": 0.9, "bbox": [280, 80, 360, 470]}], 640, 480)
        frames += 1
        time.sleep(0.5)
    mgr.stop(drain_timeout=5)
    spoken = engine.spoken.count("Person ahead.")
    return {"frames_with_person": frames, "times_announced": spoken,
            "suppressed": mgr.stats["suppressed_duplicate"], "passed": 1 <= spoken <= 2}


def scenario_disconnections() -> dict:
    engine = ConsoleEngine(printer=None)
    app = SmartSpectaclesApp(camera_source="no_camera_here.mp4", sensor="COM_MISSING", detector="none",
                             engine=engine, display=False, ocr_enabled=False)
    app.start()
    app.run(duration=2.5)
    heard = engine.spoken
    expected = ["Camera disconnected.", "Distance sensor not responding. Walk carefully.",
                "Object detection is not available."]
    return {"announced": heard, "passed": all(e in heard for e in expected)}


def write_report(results: dict, path: Path) -> None:
    c = results["continuous"]
    lines = [
        "# Integration Testing Report (Member 4)",
        "",
        "Simulated camera, distance sensor and detector, and an OCR stub with EasyOCR-like latency (2.5 s). "
        f"Speech is timed like real speech at {TTS_RATE} wpm. Generated by `demos/evaluate_integration.py`.",
        "",
        "| # | Scenario | Result |",
        "|---|---|---|",
    ]
    names = {"continuous": "Continuous operation", "simultaneous": "Multiple simultaneous detections",
             "urgent_during_ocr": "Urgent alert during OCR reading", "duplicates": "Duplicate prevention",
             "disconnections": "Disconnection handling"}
    for i, (key, label) in enumerate(names.items(), 1):
        lines.append(f"| {i} | {label} | {'PASS' if results[key]['passed'] else 'FAIL'} |")
    lines += [
        "",
        "## 1. Continuous operation",
        "",
        f"- Runtime: {c['runtime_sec']} s, camera frames: {c['camera_frames']}, detection runs: {c['detection_runs']}, "
        f"sensor readings: {c['sensor_readings']}",
        f"- OCR requests: {c['ocr_requests']}, texts read aloud: {c['ocr_texts_read']}",
        f"- Alerts: {json.dumps(c['alerts'])}",
        f"- Queue wait before speaking (s), max per priority: {json.dumps(c['queue_wait_sec']['by_priority_max'])}",
        f"- Errors: {c['errors'] or 'none'}",
        "",
        "### Latency: data captured -> speech starts",
        "",
        "Measured from the moment a sensor reading or camera frame arrives until its announcement starts playing "
        "(queueing + priority handling; audio device latency not included, see `reports/tts_latency.json`). "
        "Obstacle beeps start on the reading itself, before any speech.",
        "",
        "| Source | Median (s) | 95th percentile (s) | Announcements |",
        "|---|---:|---:|---:|",
        *[f"| {k} | {v['median']} | {v['p95']} | {v['n']} |" for k, v in c["end_to_end_sec"].items()],
        "",
        "## 2. Multiple simultaneous detections",
        "",
        "Six objects, an obstacle at 45 cm, OCR text and a status message, all submitted at once. Spoken order:",
        "",
        *[f"{n}. {t}" for n, t in enumerate(results["simultaneous"]["spoken_order"], 1)],
        "",
        "## 3. Urgent alert during OCR reading",
        "",
        f"- Critical obstacle alert waited **{results['urgent_during_ocr']['critical_wait_ms']} ms** before speaking",
        f"- OCR text interrupted: {results['urgent_during_ocr']['ocr_interrupted']}, "
        f"re-read after the warning: {results['urgent_during_ocr']['ocr_resumed_after_warning']}",
        "",
        "## 4. Duplicate prevention",
        "",
        f"- Same person in {results['duplicates']['frames_with_person']} consecutive detections over 10 s "
        f"-> announced {results['duplicates']['times_announced']} time(s) "
        f"({results['duplicates']['suppressed']} repeats suppressed)",
        "",
        "## 5. Disconnection handling",
        "",
        *[f"- \"{t}\"" for t in results["disconnections"]["announced"]],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=60.0, help="continuous-run length in seconds")
    args = parser.parse_args()
    results = {}
    for name, fn in [("simultaneous", scenario_simultaneous), ("urgent_during_ocr", scenario_urgent_during_ocr),
                     ("duplicates", scenario_duplicates), ("disconnections", scenario_disconnections),
                     ("continuous", lambda: scenario_continuous(args.duration))]:
        print(f"Running {name}...")
        results[name] = fn()
        print(f"  -> {'PASS' if results[name]['passed'] else 'FAIL'}")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "integration_metrics.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_report(results, REPORTS_DIR / "integration_test_report.md")
    print(f"Report written to {REPORTS_DIR / 'integration_test_report.md'}")
    return 0 if all(r["passed"] for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
