"""Tiny local intent matcher for device commands Lexi handles itself.

Deliberately small and literal: only the phrasings that should NEVER round-trip
to the brain (media control) match here — everything else falls through to the
LLM. This is what lets music work even when alison's brain is offline.

Returns one of:
  {"action": "stop"}
  {"action": "next"}
  {"action": "livestream"}
  {"action": "play", "query": <track>}
  {"action": "play_playlist", "query": <name>|None, "shuffle": bool, "all": bool}
"""
from __future__ import annotations

import re

# Optional leading wake word ("hey jarvis ...") in case a bit of it lands in the
# transcript, plus common filler/polite prefixes ("just", "okay", "can you", …)
# so "just stop" / "okay skip" still match instead of falling through to the brain.
_LEAD = (
    r"^\s*(?:hey\s+\w+[,.\s]+)?"
    r"(?:(?:just|okay|ok|yeah|yes|please|can you|could you|would you|hey)\s+)*"
)
_TRAIL = r"[.?!]*\s*$"

_STOP = re.compile(
    _LEAD + r"(?:stop|pause)(?:\s+(?:the\s+)?(?:music|song|playback|audio|it))?" + _TRAIL, re.I
)
_NEXT = re.compile(
    _LEAD + r"(?:next|skip)(?:\s+(?:this\s+|the\s+)?(?:song|track|one))?" + _TRAIL, re.I
)

# "play/join/tune in to [the] live stream / livestream / radio / station", or
# just "[the] live stream". People start talking right after the wake word, so the
# first word is often cut off: "join the live stream" arrives as "on the live
# stream" (twice on the Pi). The verb is optional and those leftovers are allowed.
# Must be tested BEFORE _PLAY, or "play the live stream" is read as a track title.
_LIVESTREAM = re.compile(
    _LEAD + r"(?:(?:play|put on|start|join|tune in ?to|on|in|to)\s+)?(?:the\s+)?"
    r"(?:live\s*stream|radio|station)" + _TRAIL,
    re.I,
)

# "shuffle [the] [playlist] X"  |  "shuffle my music / everything / all"
_SHUFFLE = re.compile(_LEAD + r"shuffle\s+(?:the\s+)?(?:playlist\s+)?(.+?)" + _TRAIL, re.I)
# "play [the] playlist X [on shuffle|shuffled]"
_PLAYLIST = re.compile(
    _LEAD + r"(?:play|put on|start)\s+(?:the\s+)?playlist\s+(.+?)(\s+(?:on\s+shuffle|shuffled))?" + _TRAIL,
    re.I,
)
# "play X [on shuffle|shuffled]"  (single track, unless the shuffle suffix is present). The longer openings come
# first: alternation takes the leftmost one that fits, so with bare "play" first, "play me a song" searched for
# "me a song".
_PLAY = re.compile(
    _LEAD + r"(?:start playing|play some|play me|put on|play)\s+(.+?)(\s+(?:on\s+shuffle|shuffled))?" + _TRAIL,
    re.I,
)

_ALL_MUSIC = {"my music", "everything", "all", "music", "all music", "my library", "all my music"}

# "play a song", "play something": no title, so the whole library on shuffle. Searched as a title, "a song" found
# the audiobook "Song of Swords".
_ANY_MUSIC = _ALL_MUSIC | {
    "a song", "song", "songs", "some songs", "a track", "something", "anything", "some music",
    "a random song", "random song", "random songs", "random music", "any song", "any music",
}


# Long recordings. Whisper writes "D&D" in many ways, and "end the session" often arrives as "and the session"
# or "end of the session".
_DND = r"(?:d\s*(?:&|and|n)\s*d|dungeons\s*(?:&|and)\s*dragons)"
_RECORDING_SUBJECT = (
    rf"(?:(?:the|a|an|our|my|this)\s+)?(?:new\s+)?"
    rf"(?:{_DND}\s+(?:session|game|recording)|{_DND}|session|recording)"
)
_RECORDING_START = re.compile(
    _LEAD + rf"(?:(?:start|begin)(?:\s+(?:to\s+)?record(?:ing)?)?|record)\s+{_RECORDING_SUBJECT}" + _TRAIL, re.I)
_RECORDING_PAUSE = re.compile(_LEAD + rf"pause\s+{_RECORDING_SUBJECT}" + _TRAIL, re.I)
_RECORDING_RESUME = re.compile(
    _LEAD + rf"(?:resume|continue|unpause|restart)\s+{_RECORDING_SUBJECT}" + _TRAIL, re.I)
_RECORDING_END = re.compile(
    _LEAD + rf"(?:(?:end|stop|finish)(?:\s+recording)?|and|in)(?:\s+of)?\s+{_RECORDING_SUBJECT}" + _TRAIL, re.I)


def match_recording_intent(text: str) -> str | None:
    """"start", "pause", "resume" or "end" when this is about a long recording, else None."""
    for action, pattern in (("start", _RECORDING_START), ("pause", _RECORDING_PAUSE),
                            ("resume", _RECORDING_RESUME), ("end", _RECORDING_END)):
        if pattern.match(text):
            return action
    return None


def match_media_intent(text: str) -> dict | None:
    if _STOP.match(text):
        return {"action": "stop"}
    if _NEXT.match(text):
        return {"action": "next"}
    if _LIVESTREAM.match(text):
        return {"action": "livestream"}

    m = _SHUFFLE.match(text)
    if m:
        target = m.group(1).strip()
        is_all = target.lower() in _ALL_MUSIC
        return {"action": "play_playlist", "query": None if is_all else target,
                "shuffle": True, "all": is_all}

    m = _PLAYLIST.match(text)
    if m:
        return {"action": "play_playlist", "query": m.group(1).strip(),
                "shuffle": bool(m.group(2)), "all": False}

    m = _PLAY.match(text)
    if m:
        query = m.group(1).strip()
        if not query:
            return None
        if query.lower() in _ANY_MUSIC:
            return {"action": "play_playlist", "query": None, "shuffle": True, "all": True}
        # "play X on shuffle" (no "playlist" keyword) → treat X as a collection.
        if m.group(2):
            return {"action": "play_playlist", "query": query, "shuffle": True, "all": False}
        return {"action": "play", "query": query}

    return None
