"""Carries out timer commands and words the answers."""
from __future__ import annotations

import re

from .durations import join_spoken, speak_duration
from .store import Timer, TimerStore
from .timer_intents import TimerIntent

MAX_SECONDS = 24 * 3600
LATE_SECONDS = 60  # only a timer that ended while Lexi was off is later than this


class TimerHandler:
    def __init__(self, store: TimerStore):
        self._store = store

    @property
    def has_timers(self) -> bool:
        return bool(self._store.timers)

    def handle(self, intent: TimerIntent, *, just_silenced: bool = False) -> str:
        """Returns what to say. ``just_silenced``: a timer was ringing until this was said."""
        if intent.action == "set":
            return self._set(intent)
        meant = self._store.timers if intent.every else self._store.find(intent.name, intent.seconds)
        if not meant and just_silenced and intent.action == "cancel":
            return "Okay."  # they meant the one that was ringing
        if not self.has_timers:
            return "You don't have any timers."
        if not meant:
            wanted = intent.name or speak_duration(intent.seconds or 0)
            return f"I don't have a timer for {wanted}. You have {self._labels(self._store.timers, articles=True)}."
        return self._cancel(intent, meant) if intent.action == "cancel" else self._say_time_left(meant)

    def take_announcement(self) -> str | None:
        """What to say about timers that have just ended, if any."""
        due = self._store.take_due()
        if not due:
            return None
        late = -self._store.seconds_left(due[0])
        if late > LATE_SECONDS:
            return f"Your {self._labels(due)} finished {speak_duration(late)} ago."
        return f"Your {self._labels(due)} {'is' if len(due) == 1 else 'are'} done."

    def _set(self, intent: TimerIntent) -> str:
        if not intent.seconds:
            return "For how long? Say, for example, set a timer for 10 minutes."
        if intent.seconds > MAX_SECONDS:
            return "Sorry, a timer can't be longer than 24 hours."
        self._store.add(intent.seconds, intent.name)
        return f"{f'{intent.name} timer'.strip().capitalize()} set for {speak_duration(intent.seconds)}."

    def _cancel(self, intent: TimerIntent, meant: list[Timer]) -> str:
        if len(meant) > 1 and not intent.every:
            return f"You have {self._labels(meant, articles=True)}. Say which one, or say cancel all timers."
        self._store.remove(meant)
        return f"Okay, I cancelled your {self._labels(meant)}."

    def _say_time_left(self, meant: list[Timer]) -> str:
        if len(meant) == 1:
            return f"{speak_duration(self._store.seconds_left(meant[0]))} left on your {meant[0].label}."
        return join_spoken([f"{speak_duration(self._store.seconds_left(timer))} left on your {timer.label}"
                            for timer in meant]) + "."

    @staticmethod
    def _labels(timers: list[Timer], *, articles: bool = False) -> str:
        return join_spoken([(_article(timer.label) if articles else "") + timer.label for timer in timers])


def _article(label: str) -> str:
    return "an " if re.match(r"[aeiou]|(?:8\d?|11|18)\b", label) else "a "
