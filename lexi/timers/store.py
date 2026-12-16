"""The running timers. They are kept on disk, so a restart doesn't lose them."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

from .durations import speak_duration

logger = logging.getLogger(__name__)

FORGET_AFTER_SECONDS = 3600  # a timer that ended longer ago than this, while Lexi was off, no longer matters
MIN_NAME_SIMILARITY = 0.7


@dataclass(frozen=True)
class Timer:
    ends_at: float  # Unix time, which still means the same after a restart
    seconds: int
    name: str = ""

    @property
    def label(self) -> str:
        """"pasta timer" or "10 minute timer"."""
        length = re.sub(r"(hour|minute|second)s", r"\1", speak_duration(self.seconds))
        return f"{self.name or length} timer"


class TimerStore:
    def __init__(self, path: str | os.PathLike, now: Callable[[], float] = time.time):
        self._path = Path(path)
        self._now = now
        self._timers = self._load()

    @property
    def timers(self) -> list[Timer]:
        """The soonest one first."""
        return list(self._timers)

    def add(self, seconds: int, name: str = "") -> Timer:
        timer = Timer(self._now() + seconds, seconds, name)
        self._keep([*self._timers, timer])
        return timer

    def remove(self, timers: list[Timer]) -> None:
        self._keep([timer for timer in self._timers if timer not in timers])

    def find(self, name: str = "", seconds: int | None = None) -> list[Timer]:
        """The timers meant by this name or length; all of them without either."""
        if name:
            exact = [timer for timer in self._timers if timer.name == name]
            return exact or [timer for timer in self._timers if timer.name and
                             SequenceMatcher(None, timer.name, name).ratio() >= MIN_NAME_SIMILARITY]
        if seconds is not None:
            return [timer for timer in self._timers if timer.seconds == seconds]
        return self.timers

    def seconds_left(self, timer: Timer) -> float:
        return timer.ends_at - self._now()

    def take_due(self) -> list[Timer]:
        """The timers that have ended. Each is returned once."""
        now = self._now()
        if not self._timers or self._timers[0].ends_at > now:
            return []
        due = [timer for timer in self._timers if timer.ends_at <= now]
        self.remove(due)
        forgotten = [timer for timer in due if now - timer.ends_at > FORGET_AFTER_SECONDS]
        if forgotten:
            logger.info("Dropped %d timer(s) that ended long ago.", len(forgotten))
        return [timer for timer in due if timer not in forgotten]

    def _keep(self, timers: list[Timer]) -> None:
        self._timers = sorted(timers, key=lambda timer: timer.ends_at)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            unfinished = self._path.with_suffix(".tmp")
            unfinished.write_text(json.dumps([asdict(timer) for timer in self._timers]), encoding="utf-8")
            os.replace(unfinished, self._path)
        except OSError as exc:  # they still ring, unless Lexi restarts first
            logger.warning("Could not save the timers: %s", exc)

    def _load(self) -> list[Timer]:
        try:
            saved = json.loads(self._path.read_text(encoding="utf-8"))
            return sorted((Timer(**timer) for timer in saved), key=lambda timer: timer.ends_at)
        except FileNotFoundError:
            return []
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Could not read the saved timers: %s", exc)
            return []
