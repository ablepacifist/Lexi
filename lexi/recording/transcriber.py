"""Speech-to-text for recordings, on the same ``lexi-stt`` service voice commands use.

Not ``RemoteStt``: that one gives up after 15 seconds and falls back to Whisper on this device, which is right for a
command somebody is waiting for and wrong here. Nobody is waiting for a recording, so it asks for the slower, more
accurate model and simply tries again later.
"""
from __future__ import annotations

import httpx

_REQUEST_TIMEOUT_S = 180.0


class TranscriptionUnavailable(RuntimeError):
    """The service could not be reached or failed. The audio must be kept and tried again."""


class AudioRejected(RuntimeError):
    """The service will never accept this audio."""


class RecordingTranscriber:
    def __init__(self, service_url: str, token: str, sample_rate: int):
        self._service_url = service_url.rstrip("/")
        self._token = token
        self._sample_rate = sample_rate

    def transcribe(self, audio: bytes, vocabulary: str) -> str:
        try:
            response = httpx.post(
                f"{self._service_url}/stt",
                params={"sample_rate": self._sample_rate, "profile": "recording", "vocabulary": vocabulary},
                content=audio,
                headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/octet-stream"},
                timeout=_REQUEST_TIMEOUT_S,
            )
            if response.status_code in (400, 413):
                raise AudioRejected(f"speech-to-text answered {response.status_code}")
            response.raise_for_status()
            return str(response.json()["transcript"]).strip()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            raise TranscriptionUnavailable(str(error)) from error
