"""Text-to-speech engines for AI Smart Spectacles (Member 4, Task 1).

All engines share one small interface used by the alert manager:

    engine.speak(text, should_stop=None, rate=None)  # blocks until done; True if completed
    engine.interrupt()   # thread-safe: cut the current utterance short

``should_stop`` is polled during speech. The alert manager uses it to preempt one
specific alert, so a late interrupt can never cut off the next (urgent) message.
    engine.set_rate(wpm) / engine.set_volume(0..1)
    engine.close()

``Pyttsx3Engine`` owns a dedicated thread. pyttsx3 (SAPI5 on Windows) must be
driven from the thread that created it, and its ``runAndWait()`` silently skips
every utterance after the first one when an engine is reused (pyttsx3 2.99).
We therefore drive it with ``startLoop(False)`` + ``iterate()``, which both
fixes repeated speech and lets us stop mid-sentence for urgent alerts.
"""

from __future__ import annotations

import queue
import threading
import time
from abc import ABC, abstractmethod
from typing import Callable, Optional

from config import TTS_RATE, TTS_VOICE, TTS_VOLUME


class SpeechEngine(ABC):
    """Common interface for every speech backend."""

    name = "base"

    @abstractmethod
    def speak(
        self, text: str, should_stop: Optional[Callable[[], bool]] = None, rate: Optional[int] = None
    ) -> bool:
        """Speak ``text`` (optionally at a one-off ``rate``) and block until done. False if interrupted."""

    @abstractmethod
    def interrupt(self) -> None:
        """Stop the current utterance as soon as possible (callable from any thread)."""

    def set_rate(self, words_per_minute: int) -> None:  # pragma: no cover - optional
        pass

    def set_volume(self, volume: float) -> None:  # pragma: no cover - optional
        pass

    def close(self) -> None:  # pragma: no cover - optional
        pass


class Pyttsx3Engine(SpeechEngine):
    """Offline speech using pyttsx3, run on its own thread."""

    name = "pyttsx3"
    _POLL_SEC = 0.01

    def __init__(
        self,
        rate: int = TTS_RATE,
        volume: float = TTS_VOLUME,
        voice: Optional[str] = TTS_VOICE,
        start_timeout: float = 10.0,
    ) -> None:
        self._requests: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self._interrupt = threading.Event()
        self._ready = threading.Event()
        self._closed = False
        self._init_error: Optional[BaseException] = None
        self.voices: list[str] = []
        self._thread = threading.Thread(
            target=self._run, args=(rate, volume, voice), name="tts-pyttsx3", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(start_timeout):
            raise RuntimeError("pyttsx3 engine did not start in time.")
        if self._init_error is not None:
            raise RuntimeError(f"pyttsx3 failed to initialise: {self._init_error}") from self._init_error

    # ---- engine thread -------------------------------------------------
    def _run(self, rate: int, volume: float, voice: Optional[str]) -> None:
        com_initialised = False
        try:
            try:
                import pythoncom  # Windows only; COM must be initialised per thread

                pythoncom.CoInitialize()
                com_initialised = True
            except ImportError:
                pythoncom = None  # type: ignore[assignment]

            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", int(rate))
            engine.setProperty("volume", max(0.0, min(1.0, float(volume))))
            available = engine.getProperty("voices") or []
            self.voices = [v.name for v in available]
            if voice:
                match = next((v for v in available if voice.lower() in v.name.lower()), None)
                if match is not None:
                    engine.setProperty("voice", match.id)
            engine.startLoop(False)
        except BaseException as exc:  # noqa: BLE001 - reported to the constructor
            self._init_error = exc
            self._ready.set()
            return
        self._ready.set()

        try:
            while True:
                kind, payload = self._requests.get()
                if kind == "close":
                    break
                if kind == "prop":
                    name, value = payload  # type: ignore[misc]
                    engine.setProperty(name, value)
                    continue
                text, should_stop, rate_override, done = payload  # type: ignore[misc]
                self._interrupt.clear()  # a stale interrupt never affects a new utterance

                def stop_requested() -> bool:
                    return self._interrupt.is_set() or (should_stop is not None and should_stop())

                completed = not stop_requested()
                base_rate = engine.getProperty("rate")
                if completed and rate_override:
                    engine.setProperty("rate", int(rate_override))
                if completed:
                    engine.say(text)
                    while True:
                        engine.iterate()
                        if pythoncom is not None:
                            pythoncom.PumpWaitingMessages()
                        if stop_requested():
                            engine.stop()
                            completed = False
                            break
                        if not engine.isBusy():
                            break
                        time.sleep(self._POLL_SEC)
                if rate_override:
                    engine.setProperty("rate", base_rate)
                done.put(completed)
        finally:
            try:
                engine.endLoop()
            except Exception:  # noqa: BLE001
                pass
            if com_initialised:
                pythoncom.CoUninitialize()

    # ---- public API ----------------------------------------------------
    def speak(
        self, text: str, should_stop: Optional[Callable[[], bool]] = None, rate: Optional[int] = None
    ) -> bool:
        if self._closed or not text.strip():
            return False
        done: "queue.Queue[bool]" = queue.Queue(maxsize=1)
        self._requests.put(("say", (text, should_stop, rate, done)))
        return done.get()

    def interrupt(self) -> None:
        self._interrupt.set()

    def set_rate(self, words_per_minute: int) -> None:
        self._requests.put(("prop", ("rate", int(words_per_minute))))

    def set_volume(self, volume: float) -> None:
        self._requests.put(("prop", ("volume", max(0.0, min(1.0, float(volume))))))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._interrupt.set()
            self._requests.put(("close", None))
            self._thread.join(timeout=3.0)


class ConsoleEngine(SpeechEngine):
    """Prints messages instead of speaking: for tests, headless runs and machines without audio.

    ``simulate_duration`` makes ``speak`` take roughly as long as real speech
    would at ``rate`` words per minute, so timing and interruption behave realistically.
    """

    name = "console"

    def __init__(
        self,
        rate: int = TTS_RATE,
        simulate_duration: bool = False,
        printer: Optional[Callable[[str], None]] = print,
    ) -> None:
        self.rate = rate
        self.simulate_duration = simulate_duration
        self.printer = printer
        self.spoken: list[str] = []
        self.interrupted: list[str] = []
        self._interrupt = threading.Event()

    def speak(
        self, text: str, should_stop: Optional[Callable[[], bool]] = None, rate: Optional[int] = None
    ) -> bool:
        self._interrupt.clear()

        def stop_requested() -> bool:
            return self._interrupt.is_set() or (should_stop is not None and should_stop())

        if self.printer is not None:
            self.printer(f"[SPEAK] {text}")
        duration = len(text.split()) * 60.0 / max(1, rate or self.rate) if self.simulate_duration else 0.0
        end = time.monotonic() + duration
        while not stop_requested() and time.monotonic() < end:
            self._interrupt.wait(min(0.01, max(0.0, end - time.monotonic())))
        if stop_requested():
            self.interrupted.append(text)
            return False
        self.spoken.append(text)
        return True

    def interrupt(self) -> None:
        self._interrupt.set()

    def set_rate(self, words_per_minute: int) -> None:
        self.rate = int(words_per_minute)


def create_engine(backend: str = "auto", **kwargs) -> SpeechEngine:
    """Create a speech engine. ``auto`` uses pyttsx3 and falls back to the console."""
    backend = backend.lower()
    if backend in ("auto", "pyttsx3"):
        try:
            return Pyttsx3Engine(**kwargs)
        except Exception as exc:  # noqa: BLE001
            if backend == "pyttsx3":
                raise
            print(f"[TTS] pyttsx3 unavailable ({exc}); using console output instead.")
            return ConsoleEngine()
    if backend == "console":
        return ConsoleEngine(**kwargs)
    raise ValueError(f"Unknown TTS backend: {backend!r} (use auto, pyttsx3 or console)")


_default_engine: Optional[SpeechEngine] = None
_default_lock = threading.Lock()


def speak(text: str) -> bool:
    """Reusable one-line helper: speak ``text`` with a shared default engine (blocking)."""
    global _default_engine
    with _default_lock:
        if _default_engine is None:
            _default_engine = create_engine()
    return _default_engine.speak(text)
