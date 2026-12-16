"""Second opinion on the wake word.

The wake word detector sometimes takes a show or a conversation for "hey jarvis", with a high score over several
frames. So the sound that woke Lexi also goes to the speech server, and Lexi only carries on if that heard the wake
word too. This runs while the command is being recorded, so it adds next to no waiting.

If the speech server can't be reached the wake counts: Lexi must keep working when the other machine is off.
"""
from __future__ import annotations

import logging
import re
import threading
from collections import deque
from difflib import SequenceMatcher

from .stt_remote import RemoteStt

logger = logging.getLogger(__name__)

FRAME_SECONDS = 0.08
RECENT_SOUND_SECONDS = 1.2   # "hey jarvis" takes about one; more lets other talk drown it out
ANSWER_TIMEOUT_SECONDS = 6.0
MIN_SIMILARITY = 0.7         # lets "Jardis" and "Jorvis" through, but not "Travis"


def heard_wake_word(transcript: str, wake_word: str) -> bool:
    """Whether a word in ``transcript`` sounds like the name in ``wake_word``, which is its last word: the sound can
    start halfway through the "hey"."""
    name = wake_word.lower().split()[-1]
    words = re.findall(r"[a-z]+", transcript.lower())
    return any(SequenceMatcher(None, word, name).ratio() >= MIN_SIMILARITY for word in words)


class WakeCheck:
    def __init__(self, stt: RemoteStt, wake_word: str, sample_rate: int):
        self._stt = stt
        self._wake_word = wake_word
        self._sample_rate = sample_rate
        self._recent_frames: deque[bytes] = deque(maxlen=round(RECENT_SOUND_SECONDS / FRAME_SECONDS))
        self._answer: threading.Thread | None = None
        self._confirmed = True

    def add_audio_frame(self, frame: bytes) -> None:
        """Every 80 ms frame that the wake word detector hears."""
        self._recent_frames.append(frame)

    def start(self) -> None:
        """Ask the speech server about the sound so far, in the background."""
        sound = b"".join(self._recent_frames)
        self._recent_frames.clear()
        self._confirmed = True
        self._answer = threading.Thread(target=self._ask, args=(sound,), name="wake-check", daemon=True)
        self._answer.start()

    def is_confirmed(self) -> bool:
        """Wait for the answer to ``start``. True when nothing was asked."""
        if self._answer is not None:
            self._answer.join()
            self._answer = None
        return self._confirmed

    def _ask(self, sound: bytes) -> None:
        try:
            transcript = self._stt.transcribe_remotely(
                sound, self._sample_rate, ANSWER_TIMEOUT_SECONDS, profile="wake_word", vocabulary=self._wake_word)
        except Exception as exc:  # noqa: BLE001 - network, timeout, bad status or bad json
            logger.warning("Wake check skipped, the speech server did not answer: %s", exc)
            return
        self._confirmed = heard_wake_word(transcript, self._wake_word)
        logger.info("Wake check %s: heard %r", "passed" if self._confirmed else "failed", transcript)
