"""The sound of a finished timer.

It comes from an output stream with a callback, so it needs no thread of its own and every audio stream is still opened
and closed by the listening loop: PortAudio does not allow that from two threads at once. The pauses between the chimes
are long enough to say "hey jarvis" in.
"""
from __future__ import annotations

import math
import struct
import time
from typing import Callable

SAMPLE_RATE = 16000
CHIME_HZ = (880.0, 1174.7, 880.0, 1174.7)
NOTE_SECONDS = 0.16
PAUSE_SECONDS = 2.2
VOLUME = 0.45
FADE_SECONDS = 0.02  # without it every note starts and ends with a click


def make_chime() -> bytes:
    """One round of chimes and the pause after it, as 16-bit mono sound."""
    samples: list[int] = []
    count, fade = round(NOTE_SECONDS * SAMPLE_RATE), FADE_SECONDS * SAMPLE_RATE
    for frequency in CHIME_HZ:
        for index in range(count):
            loudness = min(1.0, index / fade, (count - index) / fade)
            samples.append(round(32767 * VOLUME * loudness * math.sin(2 * math.pi * frequency * index / SAMPLE_RATE)))
    samples += [0] * round(PAUSE_SECONDS * SAMPLE_RATE)
    return struct.pack(f"<{len(samples)}h", *samples)


class TimerRinger:
    def __init__(self, may_sound: Callable[[], bool], max_seconds: float, open_stream=None,
                 now: Callable[[], float] = time.monotonic):
        """``may_sound`` is asked all the time: while it says no, for example because Lexi listens to somebody, the
        ringer stays quiet without stopping."""
        self._may_sound = may_sound
        self._max_seconds = max_seconds
        self._open_stream = open_stream or _open_stream
        self._now = now
        self._chime = make_chime()
        self._position = 0
        self._stream = None
        self._started_at = 0.0

    @property
    def is_ringing(self) -> bool:
        return self._stream is not None

    @property
    def has_rung_long_enough(self) -> bool:
        return self.is_ringing and self._now() - self._started_at > self._max_seconds

    def start(self) -> None:
        self.stop()
        self._position = 0
        self._started_at = self._now()
        self._stream = self._open_stream(self._fill)

    def stop(self) -> None:
        if self._stream is not None:
            stream, self._stream = self._stream, None
            stream.close()

    def _fill(self, outdata, _frames, _time, _status) -> None:
        """Called by the audio system whenever it needs more sound."""
        size = len(outdata)
        if not self._may_sound():
            outdata[:] = bytes(size)
            self._position = 0
            return
        sound = self._chime[self._position:self._position + size]
        while len(sound) < size:
            sound += self._chime[:size - len(sound)]
        outdata[:] = sound
        self._position = (self._position + size) % len(self._chime)


def _open_stream(callback):  # pragma: no cover - hardware
    import sounddevice as sd  # noqa: PLC0415

    stream = sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback)
    stream.start()
    return stream
