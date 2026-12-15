"""Client for Obrenna's brain on alison.

A question is a *turn*: ``POST /api/turns`` creates it and answers at once with its id, then
``GET /api/turns/{id}/events`` streams what happens as server-sent events, so the pipeline can sentence-chunk the
answer into TTS while it is still being written. Obrenna keeps every event, so a dropped connection picks up where it
left off instead of losing the answer.

Authenticates to the Obrenna gateway with the same headless shared secret the codebase-agent uses
(``X-Obrenna-Agent-Token``). Tries the tunnel first and fails over to the LAN.

Obrenna refuses fields it does not know. It has no idea which person is speaking; what it remembers is decided by the
project a chat belongs to, and a project can have its memory switched off.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Iterator

import httpx

from .config import BrainConfig

logger = logging.getLogger(__name__)


class BrainUnreachable(RuntimeError):
    """No configured base URL (LAN or tunnel) accepted the request, or the connection was lost for good."""


# Gateway-level statuses that mean "the origin behind me is not there", as
# opposed to "the origin answered and said no". Cloudflare returns 530 when the
# tunnel has no connected origin, which is exactly what a powered-off alison
# looks like from off-site. These are retried against the next base and, if none
# answers, surface as BrainUnreachable — the signal the offline fallback waits
# for. Without this an outage arrives as a raw HTTPStatusError traceback and the
# fallback never fires.
_ORIGIN_DOWN_STATUSES = frozenset({502, 503, 504, 520, 521, 522, 523, 524, 530})

# How often to reconnect to a turn's events without receiving anything new before giving up
_MAX_FRUITLESS_RECONNECTS = 3
_RECONNECT_DELAY_S = 1.0


class BrainAuthError(RuntimeError):
    """The gateway rejected the shared secret (401/403)."""


@dataclass
class TurnResult:
    chat_id: str
    text: str


class ObrennaClient:
    def __init__(self, cfg: BrainConfig, agent_token: str):
        self._cfg = cfg
        self._token = agent_token

    def _headers(self) -> dict[str, str]:
        # Match the gateway's verifier: header OR Bearer are both accepted.
        return {"X-Obrenna-Agent-Token": self._token} if self._token else {}

    def stream_turn(
        self,
        message: str,
        *,
        chat_id: str | None = None,
        on_token=None,
        on_event=None,
    ) -> TurnResult:
        """Run one turn. Calls ``on_token(text)`` for each answer token (for live
        sentence-chunked TTS) and ``on_event(dict)`` for every event. Returns the
        chat_id + full text. Without a ``chat_id`` it starts a new chat in the
        configured project.

        Raises BrainUnreachable when no base answers, BrainAuthError when the
        token is refused, and RuntimeError when the brain could not answer.
        """
        if not chat_id and not self._cfg.project_id:
            raise BrainUnreachable("No Obrenna project is configured, so no chat can be started")
        request = {
            "message": message,
            "model_id": self._cfg.orchestrator,
            "thinking_enabled": False,
            "web_search": False,
            # One id for all attempts: Obrenna then runs the turn once, even when the first answer got lost
            "client_request_id": str(uuid.uuid4()),
        }
        if chat_id:
            request["chat_id"] = chat_id
        else:
            request["project_id"] = self._cfg.project_id

        timeout = httpx.Timeout(self._cfg.request_timeout_s, connect=self._cfg.connect_timeout_s)
        with httpx.Client(timeout=timeout, headers=self._headers()) as client:
            base, turn = self._create_turn(client, request)
            text = self._follow_turn(client, f"{base}/api/turns/{turn['id']}/events", on_token, on_event)
        return TurnResult(chat_id=turn["chat_id"], text=text)

    def _create_turn(self, client: httpx.Client, request: dict) -> tuple[str, dict]:
        """Returns the base that answered and the new turn."""
        last_error: Exception | None = None
        for base in (configured_base.rstrip("/") for configured_base in self._cfg.bases):
            try:
                response = client.post(f"{base}/api/turns", json=request)
                _raise_for_refusal(response)
                turn = response.json()
                if turn["id"] and turn["chat_id"]:
                    return base, turn
            except httpx.TransportError as error:
                logger.warning("Brain base %s unreachable (%s); trying next.", base, error)
                last_error = error
            except httpx.HTTPStatusError as error:
                # A gateway that is up but has no origin behind it is still an
                # outage; anything else (a real 4xx/5xx from Obrenna itself) is
                # a genuine answer and must not be retried against another base.
                if error.response.status_code not in _ORIGIN_DOWN_STATUSES:
                    raise
                logger.warning("Brain base %s returned %s (origin down); trying next.",
                               base, error.response.status_code)
                last_error = error
            except (ValueError, KeyError, TypeError) as error:
                logger.warning("Brain base %s did not answer like Obrenna; trying next.", base)
                last_error = error
        raise BrainUnreachable(f"No Obrenna base reachable ({', '.join(self._cfg.bases)})") from last_error

    def _follow_turn(self, client: httpx.Client, events_url: str, on_token, on_event) -> str:
        """Read the turn's events until it ends, reconnecting when the connection drops. Returns the answer."""
        last_sequence = -1
        streamed_text: list[str] = []
        final_text: str | None = None
        error_message: str | None = None
        fruitless_reconnects = 0

        while True:
            sequence_before = last_sequence
            try:
                with client.stream("GET", events_url, params={"after": last_sequence},
                                   headers={"Accept": "text/event-stream"}) as response:
                    _raise_for_refusal(response)
                    for event_name, data in _iter_sse(response.iter_lines()):
                        event = _loads(data)
                        if event is None:
                            continue
                        sequence = event.get("sequence")
                        if isinstance(sequence, int):  # thinking has none: it is never repeated
                            if sequence <= last_sequence:
                                continue
                            last_sequence = sequence
                        if on_event:
                            on_event(event)

                        payload = event.get("payload") or {}
                        if event_name == "agent.token":
                            token_text = payload.get("text", "")
                            if token_text:
                                streamed_text.append(token_text)
                                if on_token:
                                    on_token(token_text)
                        elif event_name == "agent.answer_reset":
                            streamed_text.clear()
                        elif event_name == "agent.done":
                            final_text = payload.get("final_text")
                        elif event_name == "agent.error":
                            error_message = payload.get("message")  # only fatal if the turn fails
                        elif event_name == "turn.completed":
                            return final_text if final_text is not None else "".join(streamed_text)
                        elif event_name == "turn.failed":
                            raise RuntimeError(f"Brain error: {payload.get('detail') or error_message or 'unknown'}")
                        elif event_name == "turn.cancelled":
                            raise RuntimeError("Brain error: the turn was cancelled")
                lost_because = "the stream ended early"
            except httpx.TransportError as error:
                lost_because = str(error)
            except httpx.HTTPStatusError as error:
                if error.response.status_code not in _ORIGIN_DOWN_STATUSES:
                    raise
                lost_because = f"status {error.response.status_code}"

            fruitless_reconnects = 0 if last_sequence > sequence_before else fruitless_reconnects + 1
            if fruitless_reconnects > _MAX_FRUITLESS_RECONNECTS:
                raise BrainUnreachable(f"Lost the connection to the brain during its answer: {lost_because}")
            logger.info("Reconnecting to the brain's answer (%s).", lost_because)
            time.sleep(_RECONNECT_DELAY_S)


def _raise_for_refusal(response: httpx.Response) -> None:
    if response.status_code in (401, 403):
        raise BrainAuthError(f"Gateway rejected the shared secret ({response.status_code}) at {response.url}")
    response.raise_for_status()


def _loads(data: str) -> dict | None:
    try:
        obj = json.loads(data)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def _iter_sse(lines: Iterator[str]) -> Iterator[tuple[str, str]]:
    """Minimal Server-Sent-Events parser.

    Yields (event, data) once per blank-line-terminated block. Defaults the event
    name to "message" per the SSE spec; comments (``: keepalive``) are ignored.
    """
    event = "message"
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\n")
        if line == "":
            if data_lines:
                yield event, "\n".join(data_lines)
            event = "message"
            data_lines = []
            continue
        if line.startswith(":"):
            continue  # comment / keepalive
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].lstrip())
    if data_lines:
        yield event, "\n".join(data_lines)
