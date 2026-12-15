"""Alert priority queue, duplicate suppression and preemption (Member 4, Task 3).

Rules:
* Lower ``Priority`` value is spoken first; equal priorities are spoken in arrival order.
* Each alert has a ``key``. A key spoken within its category cooldown is suppressed,
  so the user doesn't hear "Person ahead" every half second.
* Only one alert per key waits in the queue. A newer one replaces it, so a
  pending obstacle warning always carries the latest distance.
* Alerts older than their TTL are dropped unspoken: an object that was in
  front of the camera three seconds ago is no longer useful information.
* A CRITICAL or HIGH alert interrupts a lower-priority message that is
  being spoken. User-requested OCR text can only be interrupted by CRITICAL
  alerts, and it is re-read afterwards (up to 3 times), so the request isn't lost.
* The queue is bounded; on overflow the least important, oldest alert is dropped.
"""

from __future__ import annotations

import heapq
import itertools
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Optional, Sequence, Union

from config import ALERT_COOLDOWN_SEC, ALERT_MAX_QUEUE, ALERT_TTL_SEC, TTS_URGENT_RATE
from voice.tts_engine import SpeechEngine

_UNSET: Any = object()


class Priority(IntEnum):
    CRITICAL = 0  # imminent collision: "Stop. Obstacle very close."
    HIGH = 1  # obstacle warning, hazards, important system failures
    NORMAL = 2  # detected objects, OCR text
    LOW = 3  # routine status ("Camera connected")


@dataclass
class Alert:
    text: str
    priority: Priority
    category: str
    key: str
    created: float
    ttl: Optional[float]
    seq: int
    resumes_left: int = 0  # times it is re-queued after being interrupted
    interruptible_by: Priority = Priority.HIGH  # least urgent priority allowed to cut it off
    extra_keys: tuple[str, ...] = ()  # also marked as spoken (for combined announcements)
    source_time: Optional[float] = None  # when the triggering data was captured (frame / sensor reading)
    cancelled: bool = field(default=False, repr=False)
    preempted: bool = field(default=False, repr=False)

    def is_expired(self, now: float) -> bool:
        return self.ttl is not None and (now - self.created) > self.ttl

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "priority": self.priority.name,
            "category": self.category,
            "key": self.key,
        }


class AlertManager:
    """Thread-safe announcement scheduler in front of a ``SpeechEngine``."""

    def __init__(
        self,
        engine: SpeechEngine,
        cooldowns: Optional[dict[str, float]] = None,
        ttls: Optional[dict[str, Optional[float]]] = None,
        max_queue: int = ALERT_MAX_QUEUE,
        clock: Callable[[], float] = time.monotonic,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
        urgent_rate: Optional[int] = TTS_URGENT_RATE,
    ) -> None:
        self.engine = engine
        self.urgent_rate = urgent_rate  # CRITICAL alerts are spoken at this rate
        self.cooldowns = dict(ALERT_COOLDOWN_SEC if cooldowns is None else cooldowns)
        self.ttls = dict(ALERT_TTL_SEC if ttls is None else ttls)
        self.max_queue = max(1, int(max_queue))
        self.clock = clock
        self.on_event = on_event
        # Voice "muted" mode: only alerts at least this important (plus requested text) are spoken
        self.min_priority: Optional[Priority] = None

        self._heap: list[tuple[int, int, Alert]] = []
        self._pending: dict[str, Alert] = {}
        self._last_spoken: dict[str, float] = {}
        self._current: Optional[Alert] = None
        self._seq = itertools.count()
        self._cond = threading.Condition()
        self._worker: Optional[threading.Thread] = None
        self._running = False

        self.stats = {
            "submitted": 0,
            "spoken": 0,
            "suppressed_duplicate": 0,
            "replaced": 0,
            "expired": 0,
            "interrupted": 0,
            "dropped_overflow": 0,
        }
        # (alert, seconds from submission until speech started)
        self.latencies: list[tuple[Alert, float]] = []
        # (alert, seconds from data capture (camera frame / sensor reading) until speech started)
        self.end_to_end: list[tuple[Alert, float]] = []

    # ------------------------------------------------------------------ submit
    def submit(
        self,
        text: str,
        priority: Priority = Priority.NORMAL,
        category: str = "status",
        key: Optional[str] = None,
        ttl: Optional[float] = _UNSET,
        cooldown: Optional[float] = None,
        extra_keys: tuple[str, ...] = (),
        source_time: Optional[float] = None,
    ) -> Optional[Alert]:
        """Queue an announcement. Returns the queued ``Alert`` or None if suppressed."""
        text = " ".join(str(text).split())
        if not text:
            return None
        key = key or f"{category}:{text.lower()}"
        cooldown = self.cooldowns.get(category, 0.0) if cooldown is None else cooldown
        ttl = self.ttls.get(category) if ttl is _UNSET else ttl

        with self._cond:
            now = self.clock()
            self.stats["submitted"] += 1

            if self.min_priority is not None and priority > self.min_priority and category != "text":
                self.stats["muted"] = self.stats.get("muted", 0) + 1
                self._emit("muted", text=text, key=key)
                return None

            if cooldown > 0:
                speaking_same = self._current is not None and self._current.key == key
                last = self._last_spoken.get(key)
                if speaking_same or (last is not None and now - last < cooldown):
                    self.stats["suppressed_duplicate"] += 1
                    self._emit("suppressed", text=text, key=key)
                    return None

            existing = self._pending.get(key)
            if existing is not None:
                if existing.text == text and existing.priority <= priority:
                    self.stats["suppressed_duplicate"] += 1
                    self._emit("suppressed", text=text, key=key)
                    return None
                existing.cancelled = True  # newer information replaces the queued one
                self.stats["replaced"] += 1

            alert = Alert(
                text=text,
                priority=Priority(priority),
                category=category,
                key=key,
                created=now,
                ttl=ttl,
                seq=next(self._seq),
                resumes_left=3 if category == "text" else 0,
                interruptible_by=Priority.CRITICAL if category == "text" else Priority.HIGH,
                extra_keys=tuple(extra_keys),
                source_time=source_time,
            )
            heapq.heappush(self._heap, (int(alert.priority), alert.seq, alert))
            self._pending[key] = alert
            self._enforce_capacity()

            current = self._current
            if (
                current is not None
                and not current.preempted
                and alert.priority <= current.interruptible_by
                and alert.priority < current.priority
            ):
                # Targets this alert only (polled by the engine): it can never cut off the next one
                current.preempted = True
                self._emit("preempt", text=current.text, by=alert.text)

            self._emit("queued", **alert.to_dict())
            self._cond.notify()
            return alert

    def check_duplicate(self, keys: Union[str, Sequence[str]], category: str) -> bool:
        """True (counted once as suppressed) if *every* key is being spoken or was spoken within its cooldown.

        Used to filter the parts of a combined announcement before building its sentence,
        and for tracked objects (one key per ByteTrack ID).
        """
        keys = [keys] if isinstance(keys, str) else list(keys)
        if not keys:
            return False
        with self._cond:
            cooldown = self.cooldowns.get(category, 0.0)
            current = self._current
            now = self.clock()

            def recent(key: str) -> bool:
                last = self._last_spoken.get(key)
                return (current is not None and key in (current.key, *current.extra_keys)) or (
                    cooldown > 0 and last is not None and now - last < cooldown
                )

            duplicate = all(recent(k) for k in keys)
            if duplicate:
                self.stats["suppressed_duplicate"] += 1
            return duplicate

    def _enforce_capacity(self) -> None:
        live = [a for _, _, a in self._heap if not a.cancelled]
        while len(live) > self.max_queue:
            victim = max(live, key=lambda a: (int(a.priority), -a.seq))
            victim.cancelled = True
            self._pending.pop(victim.key, None)
            live.remove(victim)
            self.stats["dropped_overflow"] += 1
            self._emit("dropped", text=victim.text, reason="queue full")

    # ------------------------------------------------------------------ speak
    def _pop_next(self) -> Optional[Alert]:
        """Pop the most important live alert (caller holds the lock)."""
        now = self.clock()
        while self._heap:
            _, _, alert = heapq.heappop(self._heap)
            if alert.cancelled:
                continue
            self._pending.pop(alert.key, None)
            if alert.is_expired(now):
                self.stats["expired"] += 1
                self._emit("expired", text=alert.text)
                continue
            return alert
        return None

    def process_next(self, timeout: Optional[float] = 0.0) -> Optional[Alert]:
        """Speak the next alert, waiting up to ``timeout`` seconds for one. Returns it, or None."""
        with self._cond:
            alert = self._pop_next()
            if alert is None and timeout != 0.0:
                self._cond.wait(timeout)
                alert = self._pop_next()
            if alert is None:
                return None
            self._current = alert
            started = self.clock()
            self.latencies.append((alert, started - alert.created))
            if alert.source_time is not None:
                self.end_to_end.append((alert, started - alert.source_time))

        self._emit("speaking", **alert.to_dict(), wait_sec=round(started - alert.created, 3))
        try:
            completed = self.engine.speak(
                alert.text,
                should_stop=lambda: alert.preempted or not self._running_or_manual(),
                rate=self.urgent_rate if alert.priority == Priority.CRITICAL else None,
            )
        except Exception as exc:  # noqa: BLE001 - never let a TTS fault kill the loop
            completed = False
            self._emit("error", text=alert.text, error=repr(exc))

        with self._cond:
            self._current = None
            if completed:
                now = self.clock()
                for key in (alert.key, *alert.extra_keys):
                    self._last_spoken[key] = now
                self.stats["spoken"] += 1
            else:
                self.stats["interrupted"] += 1
                if alert.resumes_left > 0 and alert.key not in self._pending and self._running_or_manual():
                    alert.resumes_left -= 1
                    alert.cancelled = False
                    alert.preempted = False
                    alert.created = self.clock()
                    heapq.heappush(self._heap, (int(alert.priority), alert.seq, alert))
                    self._pending[alert.key] = alert
                    self._cond.notify()
        self._emit("spoken" if completed else "interrupted", **alert.to_dict())
        return alert

    # ------------------------------------------------------------------ worker
    def start(self) -> "AlertManager":
        if self._worker is None or not self._worker.is_alive():
            self._running = True
            self._worker = threading.Thread(target=self._loop, name="alert-manager", daemon=True)
            self._worker.start()
        return self

    def _loop(self) -> None:
        while self._running:
            self.process_next(timeout=0.2)

    def _running_or_manual(self) -> bool:
        """True while the worker runs, or when driven manually via ``process_next`` (no worker)."""
        return self._running or self._worker is None

    def stop(self, drain_timeout: float = 0.0) -> None:
        """Stop the worker. With ``drain_timeout`` > 0, first let queued alerts finish."""
        deadline = time.monotonic() + drain_timeout
        while drain_timeout > 0 and time.monotonic() < deadline and (self.pending_count() or self.is_speaking()):
            time.sleep(0.05)
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=3.0)

    # ------------------------------------------------------------------ helpers
    def clear(self, below: Priority = Priority.CRITICAL) -> int:
        """Drop queued alerts less important than ``below``. Returns how many."""
        with self._cond:
            count = 0
            for _, _, alert in self._heap:
                if not alert.cancelled and alert.priority > below:
                    alert.cancelled = True
                    self._pending.pop(alert.key, None)
                    count += 1
            return count

    def pending_count(self) -> int:
        with self._cond:
            return sum(1 for _, _, a in self._heap if not a.cancelled)

    def is_speaking(self) -> bool:
        with self._cond:
            return self._current is not None

    def _emit(self, event: str, **data: Any) -> None:
        if self.on_event is not None:
            try:
                self.on_event({"event": event, "time": time.time(), **data})
            except Exception:  # noqa: BLE001 - logging must never break alerts
                pass
