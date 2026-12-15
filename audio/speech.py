"""Member 4: Text-to-Speech facade (spec path ``audio/speech.py``).

Keeps the simple ``VoiceAssistant`` API used by ``app.py`` and the team's tests, but
all queueing and playback run through the Member 4 voice system in ``voice/``:
* ``voice.alert_manager.AlertManager``: priority queue, preemption (a CRITICAL
  alert interrupts ordinary speech mid-sentence), stale-message expiry, bounded queue.
* ``voice.tts_engine``: pyttsx3 on a dedicated thread (works around pyttsx3's
  repeated-speech bug on Windows), interruptible in ~40 ms.

The main application (``integration/main.py``) uses ``voice/`` directly and also adds
proximity beeps and pre-rendered warning clips.
"""

from __future__ import annotations

from enum import IntEnum
import threading
import time
from typing import Any, Callable, Optional

from voice.alert_manager import AlertManager, Priority
from voice.tts_engine import ConsoleEngine, SpeechEngine, create_engine


class AlertPriority(IntEnum):
    CRITICAL = 1  # Immediate close obstacle (< 80 cm) / ToF danger
    HIGH = 2  # Approaching vehicle/person or near object
    NORMAL = 3  # OCR text, standard detections, system status, low-light notice


_TO_PRIORITY = {
    AlertPriority.CRITICAL: Priority.CRITICAL,
    AlertPriority.HIGH: Priority.HIGH,
    AlertPriority.NORMAL: Priority.NORMAL,
}
_FROM_PRIORITY = {v: k for k, v in _TO_PRIORITY.items()}


class VoiceAssistant:
    """Thread-safe priority speech with duplicate suppression (backed by ``voice.AlertManager``)."""

    def __init__(
        self,
        rate: int = 175,
        volume: float = 1.0,
        cooldown_sec: float = 5.0,
        max_queue_size: int = 12,
        dry_run: bool = False,
        on_speak: Optional[Callable[[str, AlertPriority], None]] = None,
        engine: Optional[SpeechEngine] = None,
    ) -> None:
        self.rate = int(rate)
        self.volume = max(0.0, min(1.0, float(volume)))
        self.cooldown_sec = float(cooldown_sec)
        self.dry_run = bool(dry_run)
        self.on_speak = on_speak
        self.enabled: bool = True

        self._lock = threading.Lock()
        self._last_spoken_key: dict[str, float] = {}
        self._spoken_history: list[tuple[AlertPriority, str]] = []
        self._engine = engine or (
            ConsoleEngine(printer=None) if self.dry_run else create_engine("auto", rate=self.rate, volume=self.volume)
        )
        # Duplicate suppression is done here (per dedupe_key), so the manager uses no cooldowns
        self.alerts = AlertManager(self._engine, cooldowns={}, max_queue=max_queue_size, on_event=self._on_event)
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "VoiceAssistant":
        if not self._started:
            self.alerts.start()
            self._started = True
        return self

    def stop(self) -> None:
        if self._started:
            self.alerts.stop()
            self._started = False

    def close(self) -> None:
        self.stop()
        self._engine.close()

    def __enter__(self) -> "VoiceAssistant":
        return self.start()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()

    def _on_event(self, event: dict[str, Any]) -> None:
        if event.get("event") != "speaking":
            return
        prio = _FROM_PRIORITY.get(Priority[event["priority"]], AlertPriority.NORMAL)
        with self._lock:
            self._spoken_history.append((prio, event["text"]))
        if self.on_speak is not None:
            try:
                self.on_speak(event["text"], prio)
            except Exception:  # noqa: BLE001 - a callback must never break speech
                pass

    @property
    def spoken_history(self) -> list[tuple[AlertPriority, str]]:
        with self._lock:
            return list(self._spoken_history)

    def clear_pending(self) -> None:
        """Drop queued messages that are not critical (keeps the worker running)."""
        self.alerts.clear(below=Priority.CRITICAL)

    # ------------------------------------------------------------------ speaking
    def speak(
        self,
        text: str,
        priority: AlertPriority = AlertPriority.NORMAL,
        dedupe_key: Optional[str] = None,
        cooldown_sec: Optional[float] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Queue a spoken message if enabled and not recently repeated. True if queued."""
        clean = " ".join((text or "").split()).strip()
        if not clean or not self.enabled:
            return False

        ts = time.monotonic() if now is None else float(now)
        cd = self.cooldown_sec if cooldown_sec is None else float(cooldown_sec)
        key = dedupe_key or clean.lower()
        with self._lock:
            last_ts = self._last_spoken_key.get(key)
            if last_ts is not None and (ts - last_ts) < cd:
                return False
            self._last_spoken_key[key] = ts

        prio = AlertPriority(priority)
        if prio == AlertPriority.CRITICAL:
            category = "obstacle"
        elif key.startswith("ocr:"):
            category = "text"  # user-requested: never dropped, resumes after interruptions
        else:
            category = "object"
        return self.alerts.submit(clean, _TO_PRIORITY[prio], category=category, key=key, cooldown=0.0) is not None

    def announce_obstacle(
        self,
        object_name: str,
        direction: str = "ahead",
        proximity: str = "mid",
        approaching: bool = False,
        distance_cm: Optional[float] = None,
    ) -> bool:
        """Build a concise navigation warning from detection + optional ToF distance."""
        dir_phrase = {"left": "on your left", "right": "on your right", "center": "ahead", "ahead": "ahead"}.get(
            direction, "ahead"
        )
        if distance_cm is not None and 0 < distance_cm < 80:
            msg = f"Warning! {object_name} {dir_phrase}, {int(round(distance_cm))} centimeters"
            prio = AlertPriority.CRITICAL
        elif approaching:
            msg = f"Caution, {object_name} approaching {dir_phrase}"
            prio = AlertPriority.HIGH
        elif proximity == "near":
            msg = f"{object_name} {dir_phrase}, very close"
            prio = AlertPriority.HIGH
        else:
            msg = f"{object_name} {dir_phrase}"
            prio = AlertPriority.NORMAL
        return self.speak(msg, priority=prio, dedupe_key=f"obs:{object_name}:{direction}:{int(prio)}")

    def announce_ocr(self, text: str) -> bool:
        """Read extracted OCR text cleanly."""
        clean = " ".join((text or "").split()).strip()
        if not clean:
            return self.speak("No readable text found", priority=AlertPriority.NORMAL, dedupe_key="ocr:none", cooldown_sec=2.0)
        return self.speak(
            f"Text reads: {clean}", priority=AlertPriority.NORMAL, dedupe_key=f"ocr:{clean[:40]}", cooldown_sec=2.0
        )
