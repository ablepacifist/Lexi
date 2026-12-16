"""Lexicon's ``/api/recorder`` routes, where recordings and their summaries are kept.

Signed in with the tool token Lexi and Lexicon already share, not with a player's account: that token opens these
routes and nothing else.
"""
from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

_TOKEN_HEADER = "X-Lexi-Token"
_REQUEST_TIMEOUT_S = 30.0


class LexiconUnavailable(RuntimeError):
    """Lexicon could not be reached or could not answer now. The same request can work later."""


class RequestRefused(RuntimeError):
    """Lexicon answered and said no. Sending the same request again would get the same answer."""


class RecordingNotFound(RequestRefused):
    """Lexicon has no such recording: the owner deleted it on the website."""


class LexiconRecordingClient:
    def __init__(self, base_urls: list[str], token: str):
        self._base_urls = [base_url.rstrip("/") for base_url in base_urls if base_url]
        self._token = token

    def start_recording(self, type_name: str, recorder_key: str, started_at: float) -> dict:
        """Returns ``recordingId`` and the ``vocabulary``. Safe to repeat: one key is always one recording."""
        return self._request("POST", "", {
            "type": type_name, "recorderKey": recorder_key, "startedAtEpochMillis": int(started_at * 1000)})

    def add_transcript_segment(self, recording_id: int, sequence_number: int, seconds_from_start: int, text: str) -> None:
        self._request("POST", f"/{recording_id}/transcript-segments", {
            "sequenceNumber": sequence_number, "secondsFromStart": seconds_from_start, "text": text})

    def pause_recording(self, recording_id: int) -> None:
        self._request("POST", f"/{recording_id}/pause")

    def resume_recording(self, recording_id: int) -> None:
        self._request("POST", f"/{recording_id}/resume")

    def end_recording(self, recording_id: int, ended_at: float) -> None:
        self._request("POST", f"/{recording_id}/end", {"endedAtEpochMillis": int(ended_at * 1000)})

    def next_awaiting_summary(self) -> dict | None:
        return self._request("GET", "/next-awaiting-summary").get("recording")

    def save_summary(self, recording_id: int, summary: str) -> None:
        self._request("PUT", f"/{recording_id}/summary", {"summary": summary})

    def report_summary_error(self, recording_id: int, error_message: str) -> None:
        self._request("PUT", f"/{recording_id}/summary-error", {"errorMessage": error_message})

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        last_problem = "no Lexicon address is configured"
        for base_url in self._base_urls:  # LAN first, then the tunnel
            try:
                response = httpx.request(method, f"{base_url}/api/recorder/recordings{path}", json=body,
                                         headers={_TOKEN_HEADER: self._token}, timeout=_REQUEST_TIMEOUT_S)
            except httpx.HTTPError as error:
                last_problem = f"{base_url}: {error}"
                continue
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError:
                    last_problem = f"{base_url} did not answer with JSON"
                    continue
            # Only an answer from the recorder routes themselves is final. A missing token or an older Lexicon without
            # these routes is fixed by the owner, and until then nothing may be thrown away.
            if response.status_code in (400, 404, 409) and (message := _refusal_message(response)):
                raise (RecordingNotFound if response.status_code == 404 else RequestRefused)(message)
            last_problem = f"{base_url} answered {response.status_code}"
        raise LexiconUnavailable(last_problem)


def _refusal_message(response: httpx.Response) -> str | None:
    """The reason from Lexicon's recording service, or None when something else produced this answer."""
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict) and body.get("success") is False:
        return body.get("message")
    return None
