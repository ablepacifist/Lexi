"""Weather questions Lexi answers without the brain.

"What's the weather", "will it snow tomorrow" and the like are about the player's own weather place, which they chose
in Lexicon. Lexicon builds the spoken answer from the National Weather Service, so this works while alison is off.

A question with any word outside the list below may name another place ("what's the weather in Chicago"), so it is
left to the brain. The matching is the same as the Android app's.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from .media import MediaError

logger = logging.getLogger(__name__)

_ABOUT_WEATHER = re.compile(
    r"\b(?:weather|forecast|temperature|rain|raining|snow|snowing|umbrella|windy|humid|sunny|cloudy|"
    r"(?:hot|cold|warm|chilly|freezing) (?:is it|will it be|outside|today|tonight|tomorrow))\b",
    re.I,
)

# Every word that a weather question has without naming a place.
_WEATHER_QUESTION_WORDS = frozenset((
    "a about an and any are be bring call can chance check coat cold could degrees do does for forecast from get give "
    "going gonna have high hot how humid i i'll if in is it it's jacket jarvis hey like look looking low me more much "
    "my need next of on outside please rain raining right see should show snow snowing sunny cloudy temperature tell "
    "that the there this to umbrella up us warm was we wear weather what what's whats when will windy with you chilly "
    "freezing lexi now today tonight tomorrow morning afternoon evening night noon midnight day days week weekend hour "
    "hours later monday tuesday wednesday thursday friday saturday sunday o'clock am pm "
    "one two three four five six seven eight nine ten eleven twelve"
).split())


def is_local_weather_question(text: str) -> bool:
    """Whether this is a weather question that names no place, so it is about the player's own weather place."""
    if not _ABOUT_WEATHER.search(text):
        return False
    words = [word for word in re.split(r"[^a-z0-9']+", text.lower().replace("’", "'")) if word]
    return all(word in _WEATHER_QUESTION_WORDS or word[0].isdigit() for word in words)


def spoken_weather(lexicon_json: Callable[[str, dict | None], Any], question: str) -> str | None:
    """Lexicon's spoken answer for the player Lexi signs in as, or None when the brain should answer instead: Lexicon
    can't be reached, or the player has the weather turned off."""
    try:
        answer = lexicon_json("/api/weather/spoken", {"question": question})
    except MediaError as exc:
        logger.info("weather from Lexicon unavailable: %s", exc)
        return None
    if not isinstance(answer, dict) or not answer.get("enabled") or not answer.get("text"):
        return None
    return str(answer["text"])
