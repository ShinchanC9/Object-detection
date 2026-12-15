"""Unit tests for Member 4 Voice (audio/speech.py) and Member 1 ToF Sensors (sensors/tof_sensor.py)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.speech import AlertPriority, VoiceAssistant  # noqa: E402
from sensors.tof_sensor import DistanceReading, ToFSensorReader  # noqa: E402


def test_voice_assistant_priority_and_dedupe() -> None:
    spoken: list[tuple[AlertPriority, str]] = []
    va = VoiceAssistant(
        cooldown_sec=5.0,
        dry_run=True,
        on_speak=lambda txt, prio: spoken.append((prio, txt)),
    )

    assert va.speak("Person ahead", priority=AlertPriority.NORMAL, dedupe_key="p1", now=0.0) is True
    # Duplicate within cooldown is suppressed
    assert va.speak("Person ahead", priority=AlertPriority.NORMAL, dedupe_key="p1", now=1.0) is False
    # Different critical alert is allowed immediately
    assert va.speak("Stop! Obstacle front", priority=AlertPriority.CRITICAL, dedupe_key="tof", now=1.0) is True

    with va:
        deadline = time.monotonic() + 2.0
        while len(va.spoken_history) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)

    assert len(spoken) == 2
    assert any(p == AlertPriority.CRITICAL for p, _ in spoken)


def test_tof_sensor_json_parsing_and_simulation() -> None:
    reader = ToFSensorReader(max_valid_cm=300.0)
    parsed = reader.parse_json_payload('{"front_distance": 65, "left_distance": 819, "right_distance": -1}')
    assert parsed == DistanceReading(front_cm=65.0, left_cm=None, right_cm=None)
    assert parsed.min_valid_cm == 65.0
    assert parsed.closest_direction == "front"

    reader.set_simulated(front_cm=120, left_cm=55, right_cm=90)
    sim = reader.read()
    assert sim is not None
    assert sim.closest_direction == "left"
    assert sim.min_valid_cm == 55.0
    assert sim.to_contract_dict() == {
        "front_distance": 120,
        "left_distance": 55,
        "right_distance": 90,
    }
