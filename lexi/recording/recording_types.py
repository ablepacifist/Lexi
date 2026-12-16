"""What can be recorded, and what its summary must contain. A new kind of recording is one more entry here, plus its
name in Lexicon's ``RecordingType`` and the words that start it in ``intents.py``."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SummarySection:
    heading: str
    guidance: str


@dataclass(frozen=True)
class RecordingType:
    name: str            # must match Lexicon's RecordingType
    spoken_name: str     # how Lexi says it out loud
    description: str     # tells the brain what it is reading
    ignore: str          # what does not belong in the summary
    summary_sections: tuple[SummarySection, ...]


DND_SESSION = RecordingType(
    name="DND_SESSION",
    spoken_name="D and D session",
    description="a Dungeons & Dragons session played around a table",
    ignore="rules questions, snacks, jokes about real life and other talk that is not part of the game",
    summary_sections=(
        SummarySection("Story", "what happened, in order, as a short recap in the past tense"),
        SummarySection("People and places", "a bullet for each character, NPC and location that mattered, "
                                            "with one line about each"),
        SummarySection("Open threads", "a bullet for each unfinished quest, promise, mystery or decision "
                                       "to pick up next time"),
        SummarySection("Loot and rewards", "a bullet for each item, amount of gold and XP that was really gained, "
                                           "spent or lost in the end. Leave out prices and offers that were not accepted"),
        SummarySection("Best moments", "a bullet for each funny line, clever idea or memorable dice roll"),
    ),
)

RECORDING_TYPES: dict[str, RecordingType] = {DND_SESSION.name: DND_SESSION}
