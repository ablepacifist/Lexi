"""Wake word via openWakeWord (local ONNX). Lazy import.

``detect`` takes one 80 ms frame (int16 PCM) and returns True once the wake
word's score has stayed at or above ``wake_threshold`` for ``wake_frames``
frames in a row (see :class:`WakeGate`).
"""
from __future__ import annotations

import logging

from ..config import EngineConfig

logger = logging.getLogger(__name__)


class WakeGate:
    """Decides when a run of per-frame scores counts as the wake word.

    A single frame over the threshold is not enough: on the Pi, TV dialogue and
    people talking produced one-frame spikes that woke Lexi up dozens of times
    (2026-11-23 to 2026-12-07), while a real "hey jarvis" scores high across
    several frames. Requiring ``frames`` frames in a row filters the spikes out.
    """

    def __init__(self, threshold: float, frames: int):
        self.threshold = threshold
        self.frames = max(1, frames)
        self._run = 0
        self._peak = 0.0
        self.last_peak = 0.0     # highest score in the run that woke Lexi
        self.last_frames = 0     # how many frames that run lasted

    def update(self, score: float) -> bool:
        """Feed one frame's score. True when the run reaches ``frames``."""
        if score >= self.threshold:
            self._run += 1
            self._peak = max(self._peak, score)
            if self._run >= self.frames:
                self.last_peak, self.last_frames = self._peak, self._run
                self.reset()
                return True
            return False
        if self._run:
            # A run that ended too soon: worth logging, it is what tuning needs.
            logger.info(
                "Wake word ignored: score %.2f for %d of %d frames",
                self._peak, self._run, self.frames,
            )
        self.reset()
        return False

    def reset(self) -> None:
        self._run = 0
        self._peak = 0.0


class OpenWakeWord:
    def __init__(self, cfg: EngineConfig):
        self._cfg = cfg
        self._model = None
        self.gate = WakeGate(cfg.wake_threshold, cfg.wake_frames)

    def _ensure(self):
        if self._model is not None:
            return
        try:
            from openwakeword.model import Model  # noqa: PLC0415
        except Exception as exc:  # pragma: no cover - dep dependent
            raise RuntimeError(
                "openwakeword is not installed. Install Lexi's engine deps on "
                "the aragon device (see requirements.txt)."
            ) from exc
        logger.info("Loading wake word model=%s (onnx)", self._cfg.wake_model)
        # inference_framework="onnx": tflite-runtime has no Python 3.13 wheel, so
        # we run the ONNX models on onnxruntime (already a faster-whisper/piper dep).
        self._model = Model(
            wakeword_models=[self._cfg.wake_model], inference_framework="onnx"
        )

    def detect(self, frame: bytes) -> bool:  # pragma: no cover - model dependent
        self._ensure()
        import numpy as np  # noqa: PLC0415
        samples = np.frombuffer(frame, dtype=np.int16)
        scores = self._model.predict(samples)
        return self.gate.update(max(scores.values(), default=0.0))

    def reset(self) -> None:  # pragma: no cover - model dependent
        """Clear the streaming prediction buffer between turns so residual audio
        (the tail of a spoken command) can't immediately re-fire the wake word."""
        self.gate.reset()
        if self._model is not None:
            try:
                self._model.reset()
            except Exception:
                pass
