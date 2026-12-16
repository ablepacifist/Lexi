"""Spoken lengths of time: "an hour and a half" to seconds and back."""
from __future__ import annotations

import re

_ONES = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())}
_TENS = {word: number * 10 for number, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_UNIT_SECONDS = {"h": 3600, "m": 60, "s": 1}

_WORD = rf"(?:{'|'.join([*_TENS, *sorted(_ONES, key=len, reverse=True), 'hundred'])})"
_NUMBER = rf"(?:\d+(?:\.\d+)?|{_WORD}(?:\s+(?:and\s+)?{_WORD})*)"
_UNIT = r"(?:hours?|hrs?|minutes?|mins?|seconds?|secs?)\b"
_PART = rf"""(?:
    (?P<fraction>half|(?:a\s+)?quarter(?:\s+of)?)\s+an?\s+(?P<fraction_unit>hour|minute)\b
  | (?:(?P<number>{_NUMBER})|an?)(?P<half_before>\s+and\s+a\s+half)?\s*(?P<unit>{_UNIT})(?P<half_after>\s+and\s+a\s+half\b)?
)"""
_PART_PATTERN = re.compile(_PART, re.VERBOSE)
_WITHOUT_NAMES = re.sub(r"\(\?P<\w+>", "(?:", _PART)
DURATION_PATTERN = re.compile(rf"\b{_WITHOUT_NAMES}(?:\s+(?:and\s+)?{_WITHOUT_NAMES})*", re.VERBOSE)


def parse_duration(text: str) -> int:
    """The seconds in text that ``DURATION_PATTERN`` found."""
    total = 0.0
    for part in _PART_PATTERN.finditer(text):
        if part["fraction"]:
            share = 0.5 if part["fraction"] == "half" else 0.25
            total += share * _UNIT_SECONDS[part["fraction_unit"][0]]
            continue
        amount = _to_number(part["number"]) if part["number"] else 1
        if part["half_before"] or part["half_after"]:
            amount += 0.5
        total += amount * _UNIT_SECONDS[part["unit"][0]]
    return round(total)


def _to_number(text: str) -> float:
    if text[0].isdigit():
        return float(text)
    total = 0
    for word in text.split():
        if word == "hundred":
            total = (total or 1) * 100
        elif word != "and":
            total += _ONES.get(word, 0) or _TENS.get(word, 0)
    return total


def speak_duration(seconds: float) -> str:
    """"1 hour and 20 minutes". Leaves out seconds from 10 minutes up: nobody needs them, and they take long to say."""
    seconds = max(1, round(seconds))
    if seconds >= 600 and seconds % 60:
        seconds = round(seconds / 60) * 60
    parts = []
    for size, unit in ((3600, "hour"), (60, "minute"), (1, "second")):
        amount, seconds = divmod(seconds, size)
        if amount:
            parts.append(f"{amount} {unit}{'' if amount == 1 else 's'}")
    return join_spoken(parts)


def join_spoken(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
