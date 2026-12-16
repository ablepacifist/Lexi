"""What people say about timers. Anything that doesn't clearly match is left for the brain."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .durations import DURATION_PATTERN, parse_duration


@dataclass(frozen=True)
class TimerIntent:
    action: str                  # "set", "cancel" or "remaining"
    seconds: int | None = None   # set: how long, None if it wasn't said. cancel: the length of the timer that is meant
    name: str = ""
    every: bool = False          # "cancel all timers"


_LEAD = re.compile(r"^(?:hey\s+\w+\s+)?(?:(?:just|okay|ok|yeah|yes|please|can you|could you|would you|hey)\s+)*")
_POLITE_END = re.compile(r"\s+(?:please|thanks|thank you)$")

_D = "<d>"  # stands for the length of time, once it has been read
_ARTICLES = r"(?:(?:an?|the|my|our|another|new|one)\s+)*"
_NAME = r"[a-z][a-z']*(?:\s+[a-z][a-z']*){0,2}?"
# "said" and "sit" are how "set" is often heard
_SET = r"(?:set|said|sit|start|make|create|add|begin|give me)(?:\s+(?:me|us|up))?\s+"
_CALLED = rf"(?:\s+(?:called|named|for)\s+{_ARTICLES}(?P<name_after>{_NAME}))?"

_SET_PATTERNS = [re.compile(pattern) for pattern in (
    # "set a pasta timer for 8 minutes", "set a timer for 8 minutes for the pasta", "timer called pasta for 8 minutes"
    rf"{_SET}{_ARTICLES}(?:(?P<name>{_NAME})\s+)?timer{_CALLED}(?:\s+(?:for|of|to|at))?\s+{_D}",
    rf"(?:{_SET})?{_ARTICLES}timer(?:\s+(?:for|of|to|at))?\s+{_D}{_CALLED}",
    # "set an 8 minute pasta timer", "8 minute timer for the pasta"
    rf"(?:{_SET})?{_ARTICLES}{_D}\s+(?:(?P<name>{_NAME})\s+)?timer{_CALLED}",
)]
_SET_WITHOUT_LENGTH = re.compile(rf"{_SET}{_ARTICLES}(?:(?P<name>{_NAME})\s+)?timer")
_CANCEL = re.compile(
    r"(?:cancel|stop|delete|remove|clear|end|turn off|kill|silence|dismiss)\s+(?P<every>(?:all|every)\s+(?:of\s+)?)?"
    rf"{_ARTICLES}(?:(?P<length>{_D})\s+)?(?:(?P<name>{_NAME})\s+)?(?P<noun>timers?)"
    rf"(?:\s+for\s+{_ARTICLES}(?:(?P<length_after>{_D})|(?P<name_after>{_NAME})))?")
_QUESTION = re.compile(r"(?:how long|how much|how many|what|when|which|check|do i have|is there|are there|any|time left)\b")
_ABOUT_TIME_LEFT = re.compile(r"\b(?:left|remaining|longer|to go|running|status|check|going|done|finish(?:ed)?|go off|have)\b")
_NAMED_TIMER = re.compile(rf"\b(?:the|my|our)\s+(?P<name>{_NAME})\s+timer\b")
_TIME_LEFT_WITHOUT_TIMER = re.compile(
    rf"how (?:long|much time|much longer|many minutes)(?:\s+(?:is|are|do i have|does it have|until))*"
    rf"(?:\s+(?:left|remaining|to go))?(?:\s+(?:on|for)\s+{_ARTICLES}(?P<name>{_NAME}))?")
_SILENCE = re.compile(
    r"(?:stop|pause|cancel|dismiss|silence|quiet|be quiet|enough|that's enough|shut up|off|turn (?:it|that) off|"
    r"i heard you|got it|thanks|thank you)(?:\s+(?:it|that|the\s+(?:timer|alarm|ringing|noise)|timer|now))?")


def match_timer_intent(text: str, has_timers: bool) -> TimerIntent | None:
    """``has_timers`` lets "how long is left" through, which is about a timer only when there is one."""
    said = _normalize(text)
    lengths = DURATION_PATTERN.findall(said)
    if len(lengths) <= 1:
        seconds = parse_duration(lengths[0]) if lengths else None
        marked = said.replace(lengths[0], _D, 1) if lengths else said
        if seconds:
            for pattern in _SET_PATTERNS:
                if match := pattern.fullmatch(marked):
                    return TimerIntent("set", seconds, _name(match))
        if match := _CANCEL.fullmatch(marked):
            length = seconds if match["length"] or match["length_after"] else None
            every = bool(match["every"]) or (match["noun"] == "timers" and not length)
            return TimerIntent("cancel", length, _name(match), every)
        if match := _SET_WITHOUT_LENGTH.fullmatch(marked):
            return TimerIntent("set", None, _name(match))
    if _QUESTION.match(said) and re.search(r"\btimers?\b", said) and _ABOUT_TIME_LEFT.search(said):
        named = _NAMED_TIMER.search(said)
        return TimerIntent("remaining", name=named["name"] if named else "")
    if has_timers and _ABOUT_TIME_LEFT.search(said) and (match := _TIME_LEFT_WITHOUT_TIMER.fullmatch(said)):
        return TimerIntent("remaining", name=match["name"] or "")
    return None


def is_silence_request(text: str) -> bool:
    """Whether this means nothing but "stop ringing". Only for use while a timer rings."""
    return _SILENCE.fullmatch(_normalize(text)) is not None


def _normalize(text: str) -> str:
    said = text.lower().replace("’", "'")
    said = re.sub(r"(?<!\d)\.|\.(?!\d)|[^a-z0-9.' ]", " ", said)
    said = _LEAD.sub("", " ".join(said.split()))
    return _POLITE_END.sub("", said)


def _name(match: re.Match[str]) -> str:
    groups = match.groupdict()
    return groups.get("name") or groups.get("name_after") or ""
