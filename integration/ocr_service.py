"""On-demand OCR using Member 3's ``ocr.text_reader.TextReader``.

EasyOCR takes 1.5-4.5 s per image on CPU (see reports/ocr_testing_report.md),
and a fraction of that on a CUDA GPU (TextReader uses the GPU automatically when torch sees one).
Reading runs on a worker thread. Obstacle warnings keep working while
text is being recognised. The model loads lazily in the background at startup,
so the first request isn't delayed by model loading.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional, Sequence

import numpy as np

ResultCallback = Callable[[dict[str, Any]], None]


class OCRService:
    def __init__(
        self,
        on_result: ResultCallback,
        languages: Optional[Sequence[str]] = None,
        reader: Any = None,
    ) -> None:
        self.on_result = on_result
        self.languages = list(languages) if languages else None
        self._reader = reader
        self._busy = threading.Lock()
        self._load_lock = threading.Lock()
        self.available: Optional[bool] = True if reader is not None else None
        self.error: Optional[str] = None
        self.last_result: Optional[dict[str, Any]] = None

    def warm_up(self) -> None:
        """Import EasyOCR and load weights in the background."""
        threading.Thread(target=self._ensure_reader, name="ocr-warmup", daemon=True).start()

    def _ensure_reader(self) -> bool:
        with self._load_lock:  # warm-up and an early request must not load the model twice
            return self._load_reader()

    def _load_reader(self) -> bool:
        if self._reader is not None:
            return True
        if self.available is False:
            return False
        try:
            from ocr.text_reader import TextReader  # Member 3 (imports torch + easyocr)

            reader = TextReader(languages=self.languages)
            reader.load_model()
            self._reader = reader
            self.available = True
        except Exception as exc:  # noqa: BLE001 - missing torch/easyocr/weights
            self.available = False
            self.error = f"{type(exc).__name__}: {exc}"
        return bool(self.available)

    @property
    def busy(self) -> bool:
        return self._busy.locked()

    def request(self, frames: Sequence[np.ndarray]) -> bool:
        """Start reading the best of ``frames``. Returns False if already reading."""
        if not frames or not self._busy.acquire(blocking=False):
            return False
        threading.Thread(target=self._run, args=(list(frames),), name="ocr", daemon=True).start()
        return True

    def _run(self, frames: list[np.ndarray]) -> None:
        try:
            if not self._ensure_reader():
                result: dict[str, Any] = {"text": "", "confidence": 0.0, "error": self.error}
            else:
                try:
                    if len(frames) > 1:
                        frame, _ = self._reader.select_suitable_frame(frames)
                    else:
                        frame = frames[0]
                    # One CLAHE pass first (Member 3's report: chosen for 6/6 scene types).
                    # The 'auto' mode runs up to 3 passes, so it is only the fallback.
                    result = self._reader.read_text(frame, preprocess_mode="clahe")
                    if not result.get("text"):
                        result = self._reader.read_text(frame, preprocess_mode="auto")
                except Exception as exc:  # noqa: BLE001
                    result = {"text": "", "confidence": 0.0, "error": f"{type(exc).__name__}: {exc}"}
            self.last_result = result
            self.on_result(result)
        finally:
            self._busy.release()
