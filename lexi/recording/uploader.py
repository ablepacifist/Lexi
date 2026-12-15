"""Moves segments from disk to Lexicon: audio → text → Lexicon, and only then is the audio deleted.

Runs on its own thread. Segments go one at a time and in order, so after an outage the transcript simply catches up.
"""
from __future__ import annotations

import logging
import threading

from .lexicon_client import LexiconRecordingClient, LexiconUnavailable, RecordingNotFound, RequestRefused
from .storage import ENDED, PAUSED, RecordingFolder, RecordingState, RecordingStorage, SegmentFile, UploadState
from .transcriber import AudioRejected, RecordingTranscriber, TranscriptionUnavailable

logger = logging.getLogger(__name__)

_FIRST_RETRY_DELAY_S = 5.0
_LONGEST_RETRY_DELAY_S = 300.0


class RecordingUploader:
    def __init__(self, storage: RecordingStorage, transcriber: RecordingTranscriber, lexicon: LexiconRecordingClient):
        self._storage = storage
        self._transcriber = transcriber
        self._lexicon = lexicon
        self._new_work = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, name="recording-uploader", daemon=True).start()

    def wake_up(self) -> None:
        self._new_work.set()

    def _run(self) -> None:
        retry_delay_s = _FIRST_RETRY_DELAY_S
        while True:
            self._new_work.clear()
            try:
                self.upload_everything()
            except (LexiconUnavailable, TranscriptionUnavailable) as error:
                logger.warning("Recording upload is waiting, nothing is lost: %s", error)
            except Exception:  # noqa: BLE001 - the thread must outlive any one problem
                logger.exception("Recording upload failed; trying again later")
            else:
                retry_delay_s = _FIRST_RETRY_DELAY_S
                self._new_work.wait()
                continue
            threading.Event().wait(retry_delay_s)
            retry_delay_s = min(retry_delay_s * 2, _LONGEST_RETRY_DELAY_S)

    def upload_everything(self) -> None:
        """Upload all that is on disk now. Raises when a service is unavailable; what is left stays on disk."""
        for folder in self._storage.folders():
            self._upload_folder(folder)

    def _upload_folder(self, folder: RecordingFolder) -> None:
        # Read the state BEFORE listing the segments: the recorder writes ENDED after its last segment, so if it says
        # ENDED here, the list below is complete and the folder can go.
        recording_state = folder.read_recording_state()
        upload_state = folder.read_upload_state()
        try:
            if not upload_state.deleted_in_lexicon:
                self._open_in_lexicon(folder, recording_state, upload_state)
            for segment in folder.segment_files():
                if not upload_state.deleted_in_lexicon:
                    self._upload_segment(segment, upload_state)
                segment.path.unlink()
            if not upload_state.deleted_in_lexicon:
                self._report_state(folder, recording_state, upload_state)
        except RecordingNotFound:
            logger.info("Recording %s was deleted on the website; discarding the rest of it.", folder.recorder_key)
            upload_state.deleted_in_lexicon = True
            folder.write_upload_state(upload_state)
            for segment in folder.segment_files():
                segment.path.unlink()
        if recording_state.state == ENDED:
            folder.delete()

    def _open_in_lexicon(self, folder: RecordingFolder, recording_state: RecordingState, upload_state: UploadState) -> None:
        if upload_state.lexicon_recording_id is not None:
            return
        answer = self._lexicon.start_recording(recording_state.type_name, folder.recorder_key, recording_state.started_at)
        upload_state.lexicon_recording_id = answer["recordingId"]
        upload_state.vocabulary = answer.get("vocabulary") or ""
        folder.write_upload_state(upload_state)

    def _upload_segment(self, segment: SegmentFile, upload_state: UploadState) -> None:
        try:
            if segment.is_text:
                text = segment.path.read_text(encoding="utf-8")
            else:
                text = self._transcriber.transcribe(segment.path.read_bytes(), upload_state.vocabulary)
            if text.strip():
                self._lexicon.add_transcript_segment(
                    upload_state.lexicon_recording_id, segment.sequence_number, segment.seconds_from_start, text)
        except RecordingNotFound:
            raise
        except (AudioRejected, RequestRefused) as error:
            # Trying again cannot help, and keeping it would block everything recorded after it
            logger.error("Skipping segment %d: %s", segment.sequence_number, error)

    def _report_state(self, folder: RecordingFolder, recording_state: RecordingState, upload_state: UploadState) -> None:
        if recording_state.state == upload_state.reported_state:
            return
        recording_id = upload_state.lexicon_recording_id
        if recording_state.state == ENDED:
            self._lexicon.end_recording(recording_id, recording_state.ended_at)
        elif recording_state.state == PAUSED:
            self._lexicon.pause_recording(recording_id)
        else:
            self._lexicon.resume_recording(recording_id)
        upload_state.reported_state = recording_state.state
        folder.write_upload_state(upload_state)
