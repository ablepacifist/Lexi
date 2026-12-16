"""Long recordings: Lexi listens to something from start to end, such as a D&D session, and the brain writes a summary.

    mic frames → recorder → short audio segments on disk → uploader → speech-to-text → Lexicon
                                                                                          │
                          Lexicon ← summary ← summarizer ← Obrenna ← whole transcript ←───┘

Separate from the wake-word turn on purpose: a recording never ends because somebody paused for breath, and nothing in
it is treated as a command. The disk is the queue between recording and uploading, and Lexicon is the queue between
uploading and summarizing, so a reboot or an outage anywhere delays the work instead of losing it.
"""
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .lexicon_client import LexiconRecordingClient
from .recorder import Recorder
from .storage import RecordingStorage
from .summarizer import RecordingSummarizer
from .transcriber import RecordingTranscriber
from .uploader import RecordingUploader

if TYPE_CHECKING:
    from ..config import LexiConfig

__all__ = ["Recorder", "build_recorder"]

logger = logging.getLogger(__name__)


def build_recorder(config: "LexiConfig", voice_activity_detector) -> Recorder | None:
    """The recorder with its uploader and summarizer already running in the background, or None when this device cannot
    record. Recordings are never transcribed here: the Pi has too little memory to do it for hours."""
    token = config.tool_token()
    if not (config.recording.enabled and config.engines.stt_remote_url and token):
        logger.info("Recording is off: it needs [recording] enabled, a remote speech-to-text URL and the tool token.")
        return None

    from ..obrenna_client import ObrennaClient  # noqa: PLC0415

    storage = RecordingStorage(Path(config.recording.folder))
    lexicon = LexiconRecordingClient(
        [config.identity.lexicon_base_url, config.identity.lexicon_fallback_url], token)

    uploader = RecordingUploader(
        storage, RecordingTranscriber(config.engines.stt_remote_url, token, config.engines.sample_rate), lexicon)
    uploader.start()

    # Never falls back to the voice project: that one has a memory, and recordings must stay out of it.
    # No web search either: nothing said in a recording may end up in a search query.
    if config.recording.summary_project_id:
        brain_config = replace(config.brain, project_id=config.recording.summary_project_id, web_search=False)
        RecordingSummarizer(
            lexicon, ObrennaClient(brain_config, config.agent_token()),
            words_per_part=config.recording.summary_words_per_part,
            check_interval_s=config.recording.summary_check_interval_s,
        ).start()
    else:
        logger.info("Recordings get no summary: [recording] summary_project_id is not set.")

    return Recorder(config.recording, storage, voice_activity_detector, config.engines.sample_rate,
                    on_segment_saved=uploader.wake_up)
