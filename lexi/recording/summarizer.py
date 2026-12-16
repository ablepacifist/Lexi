"""Asks the brain to summarize finished recordings.

A five-hour transcript is far longer than the model can read at once, so it is done in two steps: notes on each part,
then one summary written from all the notes. Lexicon remembers what still needs a summary, so when the brain is off
(which is often) there is nothing to do here but ask again later.
"""
from __future__ import annotations

import logging
import re
import threading

import httpx

from ..obrenna_client import BrainAuthError, BrainUnreachable, ObrennaClient
from .lexicon_client import LexiconRecordingClient, LexiconUnavailable, RequestRefused
from .recording_types import RECORDING_TYPES, RecordingType

logger = logging.getLogger(__name__)

_ATTEMPTS_PER_SUMMARY = 2
# Reasoning models may think out loud before they answer
_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_HOUSE_RULES = (
    "The text comes from speech recognition of one microphone: names may be misspelled and it does not say who is "
    "speaking. Never invent anything. If something important is unclear, say that it is unclear. "
    "Do not use tools, and answer with the text only."
)


class SummaryFailed(RuntimeError):
    """The brain answered, but not with a usable summary."""


class RecordingSummarizer:
    def __init__(self, lexicon: LexiconRecordingClient, brain: ObrennaClient, *,
                 words_per_part: int, check_interval_s: float):
        self._lexicon = lexicon
        self._brain = brain
        self._words_per_part = words_per_part
        self._check_interval_s = check_interval_s

    def start(self) -> None:
        threading.Thread(target=self._run, name="recording-summarizer", daemon=True).start()

    def _run(self) -> None:
        pause = threading.Event()
        while True:
            try:
                while self.summarize_next():
                    pass
            except LexiconUnavailable as error:
                logger.debug("No summaries for now, Lexicon is unavailable: %s", error)
            except (BrainUnreachable, BrainAuthError, httpx.TransportError) as error:
                logger.info("A recording is waiting for the brain: %s", error)
            except Exception:  # noqa: BLE001 - the thread must outlive any one problem
                logger.exception("Summarizing failed; trying again later")
            pause.wait(self._check_interval_s)

    def summarize_next(self) -> bool:
        """Summarize one recording. False when there is none. Raises when the brain or Lexicon is unavailable, which
        leaves the recording waiting."""
        recording = self._lexicon.next_awaiting_summary()
        if recording is None:
            return False
        recording_id = recording["id"]
        logger.info("Summarizing recording %s (%d segments).", recording_id, len(recording["transcript"]))
        try:
            summary = self._write_summary(recording)
        except (SummaryFailed, httpx.HTTPStatusError) as error:
            logger.warning("No summary for recording %s: %s", recording_id, error)
            self._tell_lexicon(lambda: self._lexicon.report_summary_error(recording_id, str(error)))
            return True
        self._tell_lexicon(lambda: self._lexicon.save_summary(recording_id, summary))
        return True

    @staticmethod
    def _tell_lexicon(send) -> None:
        try:
            send()
        except RequestRefused as error:
            logger.info("Lexicon no longer wants this summary: %s", error)  # deleted or changed meanwhile

    def _write_summary(self, recording: dict) -> str:
        recording_type = RECORDING_TYPES.get(recording["type"])
        if recording_type is None:
            raise SummaryFailed(f"This version of Lexi does not know how to summarize {recording['type']}.")
        vocabulary = recording.get("vocabulary") or ""

        texts = [segment["text"] for segment in recording["transcript"]]
        notes = self._take_notes(texts, "transcript", recording_type, vocabulary)
        while len(notes) > 1 and _count_words(notes) > self._words_per_part * 2:
            shorter_notes = self._take_notes(notes, "notes", recording_type, vocabulary)
            if len(shorter_notes) >= len(notes):
                break  # not getting any shorter: let the model try with what there is
            notes = shorter_notes

        prompt = _summary_prompt(recording_type, vocabulary, notes)
        for _ in range(_ATTEMPTS_PER_SUMMARY):
            summary = self._ask_brain(prompt)
            missing_headings = _missing_headings(summary, recording_type)
            if not missing_headings:
                if _is_empty(summary):
                    raise SummaryFailed("The brain found nothing to summarize.")
                return summary
        raise SummaryFailed(f"The brain left out: {', '.join(missing_headings)}.")

    def _take_notes(self, texts: list[str], source: str, recording_type: RecordingType, vocabulary: str) -> list[str]:
        parts = split_into_parts(texts, self._words_per_part)
        return [
            self._ask_brain(_notes_prompt(recording_type, vocabulary, source, part, number, len(parts)))
            for number, part in enumerate(parts, start=1)
        ]

    def _ask_brain(self, prompt: str) -> str:
        event_types: set[str] = set()
        try:
            result = self._brain.stream_turn(  # no chat_id: every request is a new chat
                prompt, on_event=lambda event: event_types.add(event.get("type")))
        except (BrainUnreachable, BrainAuthError):
            raise
        except RuntimeError as error:  # the brain's own error event, e.g. a model it does not have
            raise SummaryFailed(str(error)) from error
        if "agent.artifact_ready" in event_types:  # the answer is then only "Created the document ..."
            raise SummaryFailed("The brain made a document instead of answering.")
        answer = _THINKING.sub("", result.text).strip()
        if not answer:
            raise SummaryFailed("The brain answered with nothing.")
        return answer


def split_into_parts(texts: list[str], words_per_part: int) -> list[str]:
    """Join consecutive texts into parts of at most ``words_per_part`` words. Nothing is dropped, and a text is only
    cut when it is longer than a whole part by itself."""
    parts: list[str] = []
    current_texts: list[str] = []
    current_word_count = 0
    for text in texts:
        words = text.split()
        pieces = [text] if len(words) <= words_per_part else [
            " ".join(words[start:start + words_per_part]) for start in range(0, len(words), words_per_part)]
        for piece in pieces:
            piece_word_count = len(piece.split())
            if current_texts and current_word_count + piece_word_count > words_per_part:
                parts.append("\n".join(current_texts))
                current_texts, current_word_count = [], 0
            current_texts.append(piece)
            current_word_count += piece_word_count
    if current_texts:
        parts.append("\n".join(current_texts))
    return parts


def _count_words(texts: list[str]) -> int:
    return sum(len(text.split()) for text in texts)


def _missing_headings(summary: str, recording_type: RecordingType) -> list[str]:
    written_headings = {line.lstrip("#").strip().rstrip(":").lower()
                        for line in summary.splitlines() if line.startswith("## ")}
    return [section.heading for section in recording_type.summary_sections
            if section.heading.lower() not in written_headings]


def _is_empty(summary: str) -> bool:
    content = [line.strip().lstrip("- ").rstrip(".").lower()
               for line in summary.splitlines() if line.strip() and not line.startswith("#")]
    return all(line == "nothing noted" for line in content)


def _vocabulary_line(vocabulary: str) -> str:
    return f"Correct spelling of names that may come up: {vocabulary}\n" if vocabulary else ""


def _notes_prompt(recording_type: RecordingType, vocabulary: str, source: str, part: str, number: int, total: int) -> str:
    topics = "\n".join(f"- {section.heading}: {section.guidance}" for section in recording_type.summary_sections)
    return (
        f"Below is part {number} of {total} of the {source} of {recording_type.description}.\n"
        f"Write brief notes on this part, at most 300 words, covering whatever it contains of:\n{topics}\n"
        f"Leave out {recording_type.ignore}.\n{_HOUSE_RULES}\n{_vocabulary_line(vocabulary)}\n"
        f"--- BEGIN ---\n{part}\n--- END ---"
    )


def _summary_prompt(recording_type: RecordingType, vocabulary: str, notes: list[str]) -> str:
    sections = "\n".join(f"## {section.heading}\n({section.guidance})" for section in recording_type.summary_sections)
    numbered_notes = "\n\n".join(f"Part {number}:\n{note}" for number, note in enumerate(notes, start=1))
    return (
        f"Below are notes, in order, on every part of {recording_type.description}.\n"
        f"Write one summary of the whole thing with exactly these headings, in this order:\n{sections}\n\n"
        "Replace the text in brackets with the content. Use plain paragraphs and \"- \" bullets only. Keep every "
        "heading; if there is nothing for one, write \"Nothing noted.\" under it. Mention each thing once.\n"
        f"{_HOUSE_RULES}\n{_vocabulary_line(vocabulary)}\n"
        f"--- BEGIN NOTES ---\n{numbered_notes}\n--- END NOTES ---"
    )
