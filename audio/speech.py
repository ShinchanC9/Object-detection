"""Member 4 — Text-to-Speech (pyttsx3) & Priority Alert Queue.

Features:
- Non-blocking background speech worker thread (never freezes video loop).
- Priority queue: CRITICAL (1) > HIGH (2) > NORMAL (3).
- Duplicate announcement suppression with per-key cooldown.
- Safe `dry_run` mode for automated testing without hardware audio output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import itertools
import queue
import threading
import time
from typing import Callable, Optional


class AlertPriority(IntEnum):
    CRITICAL = 1  # Immediate close obstacle (< 80 cm) / ToF danger
    HIGH = 2      # Approaching vehicle/person or near object
    NORMAL = 3    # OCR text, standard detections, system status, low-light notice


@dataclass(order=True)
class _QueuedAlert:
    priority: int
    seq: int
    text: str = field(compare=False)
    created_at: float = field(compare=False)


class VoiceAssistant:
    """Thread-safe priority TTS engine built on pyttsx3."""

    def __init__(
        self,
        rate: int = 175,
        volume: float = 1.0,
        cooldown_sec: float = 5.0,
        max_queue_size: int = 12,
        dry_run: bool = False,
        on_speak: Optional[Callable[[str, AlertPriority], None]] = None,
    ) -> None:
        self.rate = int(rate)
        self.volume = max(0.0, min(1.0, float(volume)))
        self.cooldown_sec = float(cooldown_sec)
        self.max_queue_size = int(max_queue_size)
        self.dry_run = bool(dry_run)
        self.on_speak = on_speak

        self._queue: queue.PriorityQueue[_QueuedAlert] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._last_spoken_key: dict[str, float] = {}
        self._spoken_history: list[tuple[AlertPriority, str]] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.enabled: bool = True

    def start(self) -> "VoiceAssistant":
        """Start background TTS worker thread."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop background TTS worker cleanly."""
        self._stop_event.set()
        self._queue.put(_QueuedAlert(AlertPriority.CRITICAL, next(self._seq), "", time.monotonic()))
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "VoiceAssistant":
        return self.start()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.stop()

    @property
    def spoken_history(self) -> list[tuple[AlertPriority, str]]:
        with self._lock:
            return list(self._spoken_history)

    def clear_pending(self) -> None:
        """Drop stale queued messages (keeps worker running)."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def speak(
        self,
        text: str,
        priority: AlertPriority = AlertPriority.NORMAL,
        dedupe_key: Optional[str] = None,
        cooldown_sec: Optional[float] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Enqueue a spoken message if enabled and not recently repeated."""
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

        # If critical obstacle arrives, drop older low-priority backlog
        if priority == AlertPriority.CRITICAL and self._queue.qsize() >= 3:
            self._drop_normal_alerts()

        if self._queue.qsize() >= self.max_queue_size:
            return False

        self._queue.put(_QueuedAlert(int(priority), next(self._seq), clean, time.monotonic()))
        return True

    def _drop_normal_alerts(self) -> None:
        kept: list[_QueuedAlert] = []
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item.priority < int(AlertPriority.NORMAL):
                kept.append(item)
        for item in kept:
            self._queue.put(item)

    def announce_obstacle(
        self,
        object_name: str,
        direction: str = "ahead",
        proximity: str = "mid",
        approaching: bool = False,
        distance_cm: Optional[float] = None,
    ) -> bool:
        """Build a concise navigation warning from detection + optional ToF distance."""
        dir_phrase = {
            "left": "on your left",
            "right": "on your right",
            "center": "ahead",
            "ahead": "ahead",
        }.get(direction, "ahead")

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
        return self.speak(f"Text reads: {clean}", priority=AlertPriority.NORMAL, dedupe_key=f"ocr:{clean[:40]}", cooldown_sec=2.0)

    def _init_backend(self):  # type: ignore[no-untyped-def]
        if self.dry_run:
            return None
        # On Windows, direct SAPI.SpVoice is reliable in background threads
        # (pyttsx3's COM event loop often stalls after the first utterance in a worker thread).
        try:
            import pythoncom  # type: ignore[import-untyped]
            import win32com.client  # type: ignore[import-untyped]

            pythoncom.CoInitialize()
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            # Map WPM (~120..240) to SAPI Rate (-10..10), keeping default 175 -> +1
            sapi_rate = max(-10, min(10, int(round((self.rate - 165) / 15.0))))
            speaker.Rate = sapi_rate
            speaker.Volume = int(round(self.volume * 100))
            return ("sapi", speaker)
        except Exception:
            pass

        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        return ("pyttsx3", engine)

    def _worker_loop(self) -> None:
        backend = None
        if not self.dry_run:
            try:
                backend = self._init_backend()
            except Exception:
                backend = None

        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._stop_event.is_set() or not item.text:
                continue

            # Skip stale non-critical warnings older than 5 seconds
            if item.priority > int(AlertPriority.CRITICAL) and (time.monotonic() - item.created_at) > 5.0:
                continue

            prio = AlertPriority(item.priority)
            with self._lock:
                self._spoken_history.append((prio, item.text))
            if self.on_speak is not None:
                try:
                    self.on_speak(item.text, prio)
                except Exception:
                    pass

            if not self.dry_run and backend is not None:
                kind, engine = backend
                try:
                    if kind == "sapi":
                        engine.Speak(item.text)
                    else:
                        engine.say(item.text)
                        engine.runAndWait()
                except Exception:
                    try:
                        backend = self._init_backend()
                    except Exception:
                        pass

        if not self.dry_run:
            try:
                import pythoncom  # type: ignore[import-untyped]
                pythoncom.CoUninitialize()
            except Exception:
                pass
