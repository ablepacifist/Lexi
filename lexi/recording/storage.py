"""Recordings on disk, until Lexicon has all of their text.

One folder per recording:

    recording.json             what it is and whether it is still going    written by the recorder only
    upload.json                how far Lexicon has got with it             written by the uploader only
    000007_000215.pcm          segment 7, starting 215 s in: raw int16 mono audio
    000008_000251.txt          segment 8: words that are already text

Each JSON file has a single writer, so the two threads can never overwrite each other's news. Every file appears under
its final name only once it is complete, so a power cut leaves no half-written segment to trip over.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

RECORDING = "RECORDING"
PAUSED = "PAUSED"
ENDED = "ENDED"

_RECORDING_FILE = "recording.json"
_UPLOAD_FILE = "upload.json"


@dataclass
class RecordingState:
    type_name: str
    started_at: float            # epoch seconds
    state: str = RECORDING
    ended_at: float | None = None


@dataclass
class UploadState:
    lexicon_recording_id: int | None = None
    vocabulary: str = ""
    reported_state: str = RECORDING
    # The owner deleted the recording on the website while it was still going: throw the rest away too.
    deleted_in_lexicon: bool = False


@dataclass(frozen=True)
class SegmentFile:
    path: Path
    sequence_number: int
    seconds_from_start: int

    @property
    def is_text(self) -> bool:
        return self.path.suffix == ".txt"


class RecordingFolder:
    def __init__(self, path: Path):
        self.path = path

    @property
    def recorder_key(self) -> str:
        return self.path.name

    def read_recording_state(self) -> RecordingState:
        return RecordingState(**self._read_json(_RECORDING_FILE))

    def write_recording_state(self, state: RecordingState) -> None:
        self._write_file(_RECORDING_FILE, json.dumps(asdict(state)).encode("utf-8"))

    def read_upload_state(self) -> UploadState:
        if not (self.path / _UPLOAD_FILE).exists():
            return UploadState()
        return UploadState(**self._read_json(_UPLOAD_FILE))

    def write_upload_state(self, state: UploadState) -> None:
        self._write_file(_UPLOAD_FILE, json.dumps(asdict(state)).encode("utf-8"))

    def write_audio_segment(self, sequence_number: int, seconds_from_start: int, audio: bytes) -> None:
        self._write_file(f"{sequence_number:06d}_{seconds_from_start:06d}.pcm", audio)

    def write_text_segment(self, sequence_number: int, seconds_from_start: int, text: str) -> None:
        self._write_file(f"{sequence_number:06d}_{seconds_from_start:06d}.txt", text.encode("utf-8"))

    def segment_files(self) -> list[SegmentFile]:
        """Segments still waiting to be uploaded, in the order they were spoken."""
        segments = []
        for path in self.path.iterdir():
            if path.suffix in (".pcm", ".txt"):
                sequence_number, seconds_from_start = path.stem.split("_")
                segments.append(SegmentFile(path, int(sequence_number), int(seconds_from_start)))
        return sorted(segments, key=lambda segment: segment.sequence_number)

    def last_written_at(self) -> float:
        # The folder's own time counts too: it moves when a segment is added, also after that segment was uploaded
        return max(path.stat().st_mtime for path in [self.path, *self.path.iterdir()])

    def delete(self) -> None:
        shutil.rmtree(self.path)

    def _read_json(self, filename: str) -> dict:
        return json.loads((self.path / filename).read_text(encoding="utf-8"))

    def _write_file(self, filename: str, content: bytes) -> None:
        unfinished_path = self.path / f"{filename}.unfinished"
        unfinished_path.write_bytes(content)
        unfinished_path.replace(self.path / filename)


class RecordingStorage:
    def __init__(self, root: Path):
        self._root = root
        root.mkdir(parents=True, exist_ok=True)

    def create(self, recorder_key: str, state: RecordingState) -> RecordingFolder:
        folder = RecordingFolder(self._root / recorder_key)
        folder.path.mkdir()
        folder.write_recording_state(state)
        return folder

    def folders(self) -> list[RecordingFolder]:
        """Every recording that is not finished with, oldest first (the keys start with the date)."""
        return [RecordingFolder(path) for path in sorted(self._root.iterdir()) if (path / _RECORDING_FILE).exists()]

    def free_bytes(self) -> int:
        return shutil.disk_usage(self._root).free
