"""Tests for Member 4 voice modules: alert priority, duplicate prevention, preemption, formatting."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice.alert_manager import AlertManager, Priority  # noqa: E402
from voice.announcer import Announcer, describe_distance, horizontal_position, pluralize  # noqa: E402
from voice.tts_engine import ConsoleEngine  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_manager(**kwargs):
    clock = FakeClock()
    engine = ConsoleEngine(printer=None)
    mgr = AlertManager(engine, clock=clock, **kwargs)
    return mgr, engine, clock


def drain(mgr: AlertManager) -> None:
    while mgr.process_next() is not None:
        pass


# ---------------------------------------------------------------- priority
def test_higher_priority_spoken_first_and_fifo_within_priority():
    mgr, engine, _ = make_manager()
    mgr.submit("status one", Priority.LOW, "status")
    mgr.submit("chair on your left", Priority.NORMAL, "object")
    mgr.submit("Stop. Obstacle, 40 centimetres.", Priority.CRITICAL, "obstacle")
    mgr.submit("person ahead", Priority.NORMAL, "object")
    mgr.submit("Obstacle ahead, 1 metre.", Priority.HIGH, "warning")
    drain(mgr)
    assert engine.spoken == [
        "Stop. Obstacle, 40 centimetres.",
        "Obstacle ahead, 1 metre.",
        "chair on your left",
        "person ahead",
        "status one",
    ]


# ---------------------------------------------------------------- duplicates
def test_repeated_announcement_suppressed_within_cooldown():
    mgr, engine, clock = make_manager(cooldowns={"object": 8.0})
    mgr.submit("Person ahead.", Priority.NORMAL, "object")
    drain(mgr)
    clock.advance(2.0)
    assert mgr.submit("Person ahead.", Priority.NORMAL, "object") is None
    clock.advance(7.0)  # 9 s after it was spoken: allowed again
    assert mgr.submit("Person ahead.", Priority.NORMAL, "object") is not None
    drain(mgr)
    assert engine.spoken == ["Person ahead.", "Person ahead."]
    assert mgr.stats["suppressed_duplicate"] == 1


def test_identical_pending_alert_is_not_queued_twice():
    mgr, engine, _ = make_manager()
    for _ in range(5):
        mgr.submit("Person ahead.", Priority.NORMAL, "object")
    assert mgr.pending_count() == 1
    drain(mgr)
    assert engine.spoken == ["Person ahead."]


def test_newer_alert_with_same_key_replaces_pending_one():
    mgr, engine, _ = make_manager()
    mgr.submit("Obstacle ahead, 1.4 metres.", Priority.HIGH, "obstacle", key="obstacle:warning")
    mgr.submit("Obstacle ahead, 1.1 metres.", Priority.HIGH, "obstacle", key="obstacle:warning")
    drain(mgr)
    assert engine.spoken == ["Obstacle ahead, 1.1 metres."]
    assert mgr.stats["replaced"] == 1


# ---------------------------------------------------------------- stale messages / overflow
def test_expired_alerts_are_dropped():
    mgr, engine, clock = make_manager(ttls={"object": 3.0, "text": None})
    mgr.submit("Chair on your left.", Priority.NORMAL, "object")
    mgr.submit("EXIT", Priority.NORMAL, "text")
    clock.advance(5.0)
    drain(mgr)
    assert engine.spoken == ["EXIT"]  # user-requested OCR text never expires
    assert mgr.stats["expired"] == 1


def test_queue_overflow_drops_least_important():
    mgr, engine, _ = make_manager(max_queue=3)
    mgr.submit("status", Priority.LOW, "status")
    mgr.submit("object a", Priority.NORMAL, "object")
    mgr.submit("object b", Priority.NORMAL, "object")
    mgr.submit("STOP", Priority.CRITICAL, "obstacle")
    drain(mgr)
    assert engine.spoken == ["STOP", "object a", "object b"]
    assert mgr.stats["dropped_overflow"] == 1


# ---------------------------------------------------------------- preemption (real threads)
def test_critical_alert_interrupts_ordinary_speech_and_ocr_text_resumes():
    engine = ConsoleEngine(rate=120, simulate_duration=True, printer=None)  # 0.5 s per word
    mgr = AlertManager(engine).start()
    try:
        mgr.submit("This is a long notice that takes several seconds to read aloud", Priority.NORMAL, "text")
        time.sleep(0.3)
        assert mgr.is_speaking()
        t0 = time.monotonic()
        mgr.submit("Stop. Obstacle, 40 centimetres.", Priority.CRITICAL, "obstacle")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and len(engine.spoken) < 2:
            time.sleep(0.02)
    finally:
        mgr.stop()
    assert engine.interrupted == ["This is a long notice that takes several seconds to read aloud"]
    assert engine.spoken[0] == "Stop. Obstacle, 40 centimetres."
    assert engine.spoken[1].startswith("This is a long notice")  # OCR text resumed after the warning
    crit_wait = next(w for a, w in mgr.latencies if a.priority == Priority.CRITICAL)
    assert crit_wait < 0.3, f"critical alert waited {crit_wait:.2f}s"
    assert time.monotonic() - t0 > 0


def test_high_alert_waits_for_ocr_text_but_critical_interrupts():
    engine = ConsoleEngine(rate=300, simulate_duration=True, printer=None)  # 0.2 s per word
    mgr = AlertManager(engine).start()
    try:
        mgr.submit("Room two zero four, artificial intelligence and robotics lab", Priority.NORMAL, "text")
        time.sleep(0.2)
        mgr.submit("Car on your right.", Priority.HIGH, "object")
        time.sleep(0.2)
        assert engine.interrupted == []  # HIGH does not cut off text the user asked for
        for _ in range(3):  # repeated critical interruptions: text still resumes each time
            mgr.submit("Stop. Obstacle ahead.", Priority.CRITICAL, "obstacle", cooldown=0)
            time.sleep(1.0)
        mgr.stop(drain_timeout=10)
    finally:
        mgr.stop()
    assert engine.spoken[-1] == "Room two zero four, artificial intelligence and robotics lab"
    assert engine.spoken.count("Stop. Obstacle ahead.") == 3


def test_lower_priority_does_not_interrupt():
    engine = ConsoleEngine(rate=600, simulate_duration=True, printer=None)
    mgr = AlertManager(engine).start()
    try:
        mgr.submit("Obstacle ahead, 1 metre, keep left", Priority.HIGH, "obstacle")
        time.sleep(0.1)
        mgr.submit("Chair on your left.", Priority.NORMAL, "object")
        mgr.stop(drain_timeout=5)
    finally:
        mgr.stop()
    assert engine.interrupted == []
    assert engine.spoken == ["Obstacle ahead, 1 metre, keep left", "Chair on your left."]


def test_concurrent_submissions_from_many_threads():
    engine = ConsoleEngine(printer=None)
    mgr = AlertManager(engine, max_queue=1000, cooldowns={}).start()

    def producer(n: int) -> None:
        for i in range(50):
            mgr.submit(f"msg {n}-{i}", Priority(i % 4), "object")

    threads = [threading.Thread(target=producer, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mgr.stop(drain_timeout=10)
    s = mgr.stats
    # every message is accounted for: spoken, outdated, or cut short by a more urgent one
    assert len(engine.spoken) + s["expired"] + s["interrupted"] == 400
    # no critical alert is ever missed or interrupted
    critical = {f"msg {n}-{i}" for n in range(8) for i in range(50) if i % 4 == 0}
    assert critical <= set(engine.spoken)


# ---------------------------------------------------------------- announcer formatting
def test_distance_thresholds_and_wording():
    mgr, engine, _ = make_manager()
    ann = Announcer(mgr, critical_cm=60, warning_cm=120, side_warning_cm=50)
    assert ann.announce_distance(180) == []  # front, beyond warning distance
    assert ann.announce_distance(None) == []
    assert ann.announce_distance(0) == []  # sensor error value
    [warn] = ann.announce_distance(96)
    [crit] = ann.announce_distance(42)
    assert warn.priority == Priority.HIGH and warn.text == "Obstacle ahead, 1 metre."
    assert crit.priority == Priority.CRITICAL and crit.text == "Stop. Obstacle, 40 centimetres."


def test_directional_distances():
    mgr, engine, _ = make_manager()
    ann = Announcer(mgr, critical_cm=60, warning_cm=120, side_warning_cm=50)
    alerts = ann.announce_distance({"front": 150.0, "left": 33.0, "right": None}, source_time=999.0)
    assert [(a.text, a.priority) for a in alerts] == [("Obstacle on your left, 30 centimetres.", Priority.HIGH)]
    assert alerts[0].source_time == 999.0
    assert ann.announce_distance({"left": 80.0, "right": 47.0})[0].text == "Obstacle on your right, 50 centimetres."
    # each direction has its own key: a wall on the left doesn't hide a new obstacle in front
    [front] = ann.announce_distance({"front": 50.0, "left": 33.0})
    assert front.priority == Priority.CRITICAL


def test_phrase_vocabulary_covers_every_obstacle_message():
    mgr, _, _ = make_manager()
    ann = Announcer(mgr)
    vocab = dict(ann.phrase_vocabulary())
    for cm in (5, 42, 59.4, 61, 99, 119):
        [alert] = Announcer(make_manager()[0]).announce_distance(cm)
        assert alert.text in vocab, alert.text
    assert vocab["Stop. Obstacle, 40 centimetres."] == Priority.CRITICAL
    assert "Camera disconnected." in vocab
    assert len(vocab) < 60  # small enough to pre-render at startup


def test_tracked_object_not_repeated_when_it_moves():
    mgr, engine, clock = make_manager(cooldowns={"object": 8.0})
    ann = Announcer(mgr)
    person = {"label": "person", "confidence": 0.9, "track_id": 7}
    ann.announce_objects([{**person, "bbox": [20, 100, 120, 470]}], 640, 480)  # on the left
    drain(mgr)
    clock.advance(1.0)
    # same ByteTrack ID, now in the middle: not announced again
    assert ann.announce_objects([{**person, "bbox": [280, 100, 360, 470]}], 640, 480) == []
    # a new person (new ID) is announced
    [alert] = ann.announce_objects([{**person, "bbox": [280, 100, 360, 470]},
                                     {"label": "person", "confidence": 0.9, "track_id": 8,
                                      "bbox": [500, 100, 600, 470]}], 640, 480)
    assert alert.text == "Person on your right."


def test_spec_format_detection_without_bbox():
    mgr, engine, _ = make_manager()
    ann = Announcer(mgr)
    [alert] = ann.announce_objects([{"label": "person", "confidence": 0.91, "bbox": None, "track_id": 1}],
                                   640, 480, distance_cm=150)
    assert alert.text == "Person ahead, 1.5 metres."


def test_object_grouping_positions_and_hazards():
    mgr, engine, _ = make_manager()
    ann = Announcer(mgr, min_detection_confidence=0.5)
    detections = [
        {"label": "chair", "confidence": 0.8, "bbox": [10, 200, 100, 400]},
        {"label": "chair", "confidence": 0.7, "bbox": [120, 200, 190, 400]},
        {"label": "person", "confidence": 0.9, "bbox": [280, 100, 360, 470]},
        {"label": "car", "confidence": 0.85, "bbox": [500, 150, 630, 400]},
        {"label": "dog", "confidence": 0.2, "bbox": [300, 300, 340, 340]},  # below threshold
    ]
    alerts = ann.announce_objects(detections, 640, 480, distance_cm=180)
    texts = {a.text: a.priority for a in alerts}
    assert texts == {
        "Car on your right.": Priority.HIGH,  # hazard: its own alert
        "Person ahead, 1.8 metres. Two chairs on your left.": Priority.NORMAL,  # one sentence, closest first
    }
    drain(mgr)
    assert engine.spoken[0] == "Car on your right."


def test_scene_sentence_skips_objects_already_announced():
    mgr, engine, clock = make_manager(cooldowns={"object": 8.0})
    ann = Announcer(mgr, max_scene_items=2)
    person = {"label": "person", "confidence": 0.9, "bbox": [280, 100, 360, 470]}
    chair = {"label": "chair", "confidence": 0.8, "bbox": [10, 200, 100, 400]}
    door = {"label": "door", "confidence": 0.8, "bbox": [500, 50, 560, 470]}
    bottle = {"label": "bottle", "confidence": 0.8, "bbox": [300, 300, 310, 320]}
    ann.announce_objects([person], 640, 480)
    drain(mgr)
    clock.advance(1.0)
    ann.announce_objects([person, chair, door, bottle], 640, 480)  # person still in view
    drain(mgr)
    # person not repeated; only the 2 closest new objects are announced
    assert engine.spoken == ["Person ahead.", "Door on your right. Chair on your left."]
    clock.advance(1.0)
    assert ann.announce_objects([person, chair, door], 640, 480) == []


def test_very_close_object_ahead_is_high_priority():
    mgr, _, _ = make_manager()
    ann = Announcer(mgr)
    [alert] = ann.announce_objects([{"label": "person", "confidence": 0.9, "bbox": [100, 0, 540, 479]}], 640, 480)
    assert alert.text == "Person very close ahead." and alert.priority == Priority.HIGH


def test_ocr_text_announcements():
    mgr, engine, _ = make_manager()
    ann = Announcer(mgr)
    ann.announce_text({"text": "COMPUTER SCIENCE DEPARTMENT", "confidence": 0.94})
    ann.announce_text({"text": "", "confidence": 0.0})
    ann.announce_text({"text": "R00M 2O4", "confidence": 0.3})
    drain(mgr)
    assert engine.spoken[0] == "COMPUTER SCIENCE DEPARTMENT"
    assert engine.spoken[1].startswith("No readable text found")
    assert engine.spoken[2] == "Text may be unclear. R00M 2O4"


def test_status_announcements_have_priorities():
    mgr, _, _ = make_manager()
    ann = Announcer(mgr)
    assert ann.announce_status("camera_disconnected").priority == Priority.HIGH
    assert ann.announce_status("camera_connected").priority == Priority.LOW
    assert ann.announce_status("camera_disconnected") is None  # duplicate pending warning


def test_helpers():
    assert describe_distance(42) == "40 centimetres"
    assert describe_distance(100) == "1 metre"
    assert describe_distance(250) == "2.5 metres"
    assert horizontal_position([0, 0, 100, 10], 640) == "on your left"
    assert horizontal_position([280, 0, 360, 10], 640) == "ahead"
    assert horizontal_position([540, 0, 640, 10], 640) == "on your right"
    assert pluralize("person", 2) == "people"
    assert pluralize("bus", 2) == "buses"
    assert pluralize("traffic light", 3) == "traffic lights"
