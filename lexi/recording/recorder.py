"""Turns the microphone frames the wake-word loop already reads into short audio segments on disk.

``add_audio_frame`` runs inside that loop, between two reads of the microphone, so it only ever does arithmetic and
appends to memory. Everything that touches the disk happens, in order, on one background thread: the SD card can take
long enough over a write to make the loop miss audio or a wake word.
"""
from __future__ import annotations

import logging
import queue
import secrets
import threading
import time
from datetime import datetime
from typing import Callable

from ..config import RecordingConfig
from .recording_types import RECORDING_TYPES, RecordingType
from .storage import ENDED, PAUSED, RECORDING, RecordingFolder, RecordingState, RecordingStorage

logger = logging.getLogger(__name__)

_BYTES_PER_SAMPLE = 2
# The voice-activity detector only takes 10, 20 or 30 ms at a time; the wake-word loop reads 80 ms.
_DETECTOR_WINDOW_S = 0.02
# A pause this long is a good place to cut: between sentences rather than inside a word.
_PAUSE_TO_CUT_AT_S = 0.6
# Less speech than this in a whole segment is a cough or a dice roll, not something to transcribe.
_MIN_SPEECH_S = 0.4


class Recorder:
    """At most one recording at a time. Used from the wake-word loop's thread only."""

    def __init__(self, config: RecordingConfig, storage: RecordingStorage, voice_activity_detector,
                 sample_rate: int, *, on_segment_saved: Callable[[], None] = lambda: None,
                 clock: Callable[[], float] = time.time):
        self._config = config
        self._storage = storage
        self._voice_activity_detector = voice_activity_detector
        self._sample_rate = sample_rate
        self._on_segment_saved = on_segment_saved
        self._clock = clock

        self._folder: RecordingFolder | None = None
        self._state: RecordingState | None = None
        self._next_sequence_number = 0
        self._last_speech_at = 0.0
        self._announcement: str | None = None
        self._clear_segment()

        self._disk_tasks: queue.Queue[Callable[[], None]] = queue.Queue()
        threading.Thread(target=self._run_disk_tasks, name="recording-disk", daemon=True).start()
        self._continue_interrupted_recording()

    # ── what the voice commands do ───────────────────────────────────────────

    @property
    def is_open(self) -> bool:
        """True from start to end, pauses included."""
        return self._state is not None

    @property
    def is_paused(self) -> bool:
        return self._state is not None and self._state.state == PAUSED

    @property
    def recording_type(self) -> RecordingType | None:
        return RECORDING_TYPES[self._state.type_name] if self._state else None

    def has_enough_disk_space(self) -> bool:
        return self._storage.free_bytes() >= self._config.min_free_disk_gb * 1024 ** 3

    def start(self, recording_type: RecordingType) -> None:
        if self.is_open:
            raise RuntimeError("a recording is already open")
        now = self._clock()
        recorder_key = f"{datetime.fromtimestamp(now):%Y-%m-%d-%H%M%S}-{secrets.token_hex(3)}"
        self._state = RecordingState(type_name=recording_type.name, started_at=now)
        self._folder = self._storage.create(recorder_key, self._state)
        self._next_sequence_number = 0
        self._last_speech_at = now
        self._clear_segment()
        logger.info("Recording %s started (%s).", recorder_key, recording_type.name)
        self._on_segment_saved()

    def pause(self) -> None:
        self._save_segment()
        self._change_state(PAUSED)

    def resume(self) -> None:
        self._clear_segment()
        self._last_speech_at = self._clock()
        self._change_state(RECORDING)

    def end(self, ended_at: float | None = None) -> None:
        self._save_segment()
        self._state.ended_at = ended_at if ended_at is not None else self._clock()
        self._change_state(ENDED)
        logger.info("Recording %s ended after %d segments.", self._folder.recorder_key, self._next_sequence_number)
        self._folder = None
        self._state = None

    # ── what the microphone loop does ────────────────────────────────────────

    def add_audio_frame(self, frame: bytes) -> None:
        if not self.is_open:
            return
        now = self._clock()
        if now - self._state.started_at > self._config.max_hours * 3600:
            self.end()
            self._announcement = "The recording reached its time limit, so I ended it."
            return
        if self.is_paused:
            return

        if not self._segment_frames:
            self._segment_started_at = now
        self._segment_frames.append(frame)
        frame_seconds = len(frame) / _BYTES_PER_SAMPLE / self._sample_rate
        self._segment_seconds += frame_seconds
        if self._contains_speech(frame):
            self._segment_speech_seconds += frame_seconds
            self._seconds_since_speech = 0.0
            self._last_speech_at = now
        else:
            self._seconds_since_speech += frame_seconds

        long_enough = self._segment_seconds >= self._config.min_segment_s
        if (long_enough and self._seconds_since_speech >= _PAUSE_TO_CUT_AT_S) \
                or self._segment_seconds >= self._config.max_segment_s:
            self._save_segment()
            self._end_if_nobody_is_there_or_the_disk_is_full(now)

    def add_spoken_text(self, text: str) -> None:
        """Words that were already transcribed, because talk at the table woke Lexi and went through a voice turn."""
        if not self.is_open or self.is_paused or not text.strip():
            return
        self._save_segment()  # what was said before it comes first
        folder, sequence_number = self._folder, self._take_sequence_number()
        seconds_from_start = self._seconds_from_start(self._clock())
        self._disk_tasks.put(lambda: folder.write_text_segment(sequence_number, seconds_from_start, text.strip()))
        self._disk_tasks.put(self._on_segment_saved)

    def take_announcement(self) -> str | None:
        """Something Lexi should say out loud because the recording ended by itself; None most of the time."""
        announcement, self._announcement = self._announcement, None
        return announcement

    def wait_for_disk(self) -> None:
        """Block until everything handed over so far is on disk."""
        self._disk_tasks.join()

    # ── inside ───────────────────────────────────────────────────────────────

    def _contains_speech(self, frame: bytes) -> bool:
        window_bytes = int(self._sample_rate * _DETECTOR_WINDOW_S) * _BYTES_PER_SAMPLE
        windows = [frame[start:start + window_bytes] for start in range(0, len(frame), window_bytes)]
        complete_windows = [window for window in windows if len(window) == window_bytes]
        speech_windows = sum(
            self._voice_activity_detector.is_speech(window, self._sample_rate) for window in complete_windows)
        # At least half, so one click does not count as speech
        return speech_windows * 2 >= len(complete_windows) > 0

    def _save_segment(self) -> None:
        if self._segment_speech_seconds >= _MIN_SPEECH_S:
            folder, sequence_number = self._folder, self._take_sequence_number()
            seconds_from_start = self._seconds_from_start(self._segment_started_at)
            audio = b"".join(self._segment_frames)
            self._disk_tasks.put(lambda: folder.write_audio_segment(sequence_number, seconds_from_start, audio))
            self._disk_tasks.put(self._on_segment_saved)
        self._clear_segment()

    def _clear_segment(self) -> None:
        self._segment_frames: list[bytes] = []
        self._segment_started_at = 0.0
        self._segment_seconds = 0.0
        self._segment_speech_seconds = 0.0
        self._seconds_since_speech = 0.0

    def _end_if_nobody_is_there_or_the_disk_is_full(self, now: float) -> None:
        if now - self._last_speech_at > self._config.end_after_silence_minutes * 60:
            self.end()
            self._announcement = "I haven't heard anyone for a while, so I ended the recording."
        elif not self.has_enough_disk_space():
            self.end()
            self._announcement = "I'm running out of storage, so I had to end the recording."

    def _change_state(self, new_state: str) -> None:
        self._state.state = new_state
        folder = self._folder
        snapshot = RecordingState(**vars(self._state))
        # Through the same queue as the segments, so ENDED can only be on disk after the last segment is
        self._disk_tasks.put(lambda: folder.write_recording_state(snapshot))
        self._disk_tasks.put(self._on_segment_saved)

    def _take_sequence_number(self) -> int:
        sequence_number = self._next_sequence_number
        self._next_sequence_number += 1
        return sequence_number

    def _seconds_from_start(self, moment: float) -> int:
        return max(0, int(moment - self._state.started_at))

    def _run_disk_tasks(self) -> None:
        while True:
            task = self._disk_tasks.get()
            try:
                task()
            except Exception:  # noqa: BLE001 - one failed write must not stop the ones after it
                logger.exception("Could not save part of the recording")
            finally:
                self._disk_tasks.task_done()

    def _continue_interrupted_recording(self) -> None:
        """Lexi restarted in the middle of a recording: carry on, or close it if that was too long ago."""
        for folder in self._storage.folders():
            state = folder.read_recording_state()
            if state.state == ENDED:
                continue
            if self.is_open:  # cannot happen with one recorder, but never leave one open forever
                state.state, state.ended_at = ENDED, folder.last_written_at()
                folder.write_recording_state(state)
                continue
            self._folder, self._state = folder, state
            self._last_speech_at = folder.last_written_at()
            # Uploaded segments are gone from the folder, so count on from the clock instead of from the files: more
            # than one segment per second is impossible, and Lexicon only needs the numbers to keep rising. The last
            # write counts as well because the Pi has no battery clock and can wake up in the past.
            self._next_sequence_number = self._seconds_from_start(max(self._clock(), self._last_speech_at)) + 1
            if self._clock() - self._last_speech_at > self._config.end_after_silence_minutes * 60:
                self.end(ended_at=self._last_speech_at)
            else:
                logger.info("Continuing recording %s after a restart.", folder.recorder_key)
