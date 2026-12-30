"""Lets the smart lights follow the music this device plays.

Lexicon moves the lights; this side only tells it what is playing and how far along
it is, and turns the sync on or off when asked ("sync the lights to the music",
"stop syncing the lights"). The Lights page and the app can do the same: there the
device is called "Lexi Pi".
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from .lights.intents import QUESTION_START, strip_lead
from .lights.model import PLURAL_NOUNS, SINGULAR_NOUNS, tokenize
from .media import MediaError, MediaPlayer

logger = logging.getLogger(__name__)

_DEVICE = {"deviceId": "lexi", "deviceName": "Lexi Pi"}
_CHECK_SECONDS = 1.0
_REPORT_SECONDS = 10.0      # Lexicon forgets what plays after 30 seconds without a report
_JUMP_SECONDS = 0.3
_RETRY_SECONDS = 30.0

_SYNC_WORDS = frozenset({"sync", "synch", "syncing", "synching", "synced", "sinking", "unsync"})
_MUSIC_WORDS = frozenset({"music", "song", "songs", "beat"})
_PLAY_WORDS = frozenset({"play", "shuffle"})    # then it is a title
_OFF_WORDS = frozenset({"off", "stop", "stopped", "end", "disable", "cancel", "unsync", "dont",
                        "don"})  # "don't" arrives as "don" and "t"


def match_light_sync_intent(text: str) -> bool | None:
    """True for "sync the lights to the music", False for "stop syncing the lights",
    None when it is about something else."""
    tokens = strip_lead(tokenize(text))
    if not tokens or tokens[0] in QUESTION_START or tokens[0] in _PLAY_WORDS:
        return None
    about_music = any(token in _MUSIC_WORDS for token in tokens)
    about_lights = any(token in SINGULAR_NOUNS or token in PLURAL_NOUNS for token in tokens)
    # Whisper often writes "sink", which may also be the light above one
    says_sync = (any(token in _SYNC_WORDS for token in tokens)
                 or ("sink" in tokens and (about_music or tokens[0] == "sink")))
    if not says_sync or not (about_music or about_lights):
        return None
    return not any(token in _OFF_WORDS for token in tokens)


@dataclass(frozen=True)
class _Report:
    media_id: int
    seconds: float
    at: float


class LightSync:
    def __init__(self, media: MediaPlayer, *, clock=time.monotonic):
        self._media = media
        self._clock = clock
        self._last: _Report | None = None    # what Lexicon thinks is playing
        self._quiet_until = 0.0

    def turn(self, on: bool) -> None:
        """Raises MediaError when Lexicon can't be reached or refuses."""
        if on:
            self._media.lexicon_send("PUT", "/api/lights/show",
                                     {"mode": "PLAYBACK", "groupName": "all", **_DEVICE})
        else:
            self._media.lexicon_send("DELETE", "/api/lights/show")

    def start(self) -> None:
        threading.Thread(target=self._run, name="lexi-light-sync", daemon=True).start()

    def _run(self) -> None:  # pragma: no cover - endless
        while True:
            time.sleep(_CHECK_SECONDS)
            try:
                self.check()
            except Exception:  # noqa: BLE001 - the music goes on without the lights
                logger.exception("could not tell Lexicon what is playing")

    def check(self) -> None:
        """Tells Lexicon when something started, stopped or jumped, and now and then in between."""
        playing = self._media.now_playing()
        now = self._clock()
        if now < self._quiet_until or (playing is None and self._last is None):
            return
        if playing is None:
            stopped, self._last = self._last, None
            self._report(stopped, playing=False)
            return
        current, last = _Report(*playing, at=now), self._last
        if (last is None or last.media_id != current.media_id or now - last.at >= _REPORT_SECONDS
                or abs(current.seconds - last.seconds - (now - last.at)) > _JUMP_SECONDS):
            self._last = current
            self._report(current, playing=True)

    def _report(self, report: _Report, *, playing: bool) -> None:
        try:
            self._media.lexicon_send("POST", "/api/lights/playback", {
                **_DEVICE, "mediaId": report.media_id, "positionSeconds": report.seconds, "playing": playing})
        except MediaError as exc:
            logger.info("Lexicon did not take what is playing: %s", exc)
            self._last = None
            self._quiet_until = self._clock() + _RETRY_SECONDS
