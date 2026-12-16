import json

import httpx
import pytest

from lexi import obrenna_client as oc
from lexi.config import BrainConfig
from lexi.obrenna_client import BrainAuthError, BrainUnreachable, ObrennaClient

TURN = {"id": "t1", "chat_id": "c1", "status": "queued"}


def sse(sequence, event_type, payload=None):
    data = {"schema_version": "obrenna.turn-event/v1", "sequence": sequence, "turn_id": "t1",
            "type": event_type, "payload": payload or {}}
    return f"id: {sequence}\nevent: {event_type}\ndata: {json.dumps(data)}\n\n"


THINKING = 'event: agent.thinking_delta\ndata: {"ephemeral": true, "payload": {"text": "hmm"}}\n\n'
ANSWER = [
    sse(0, "turn.started"),
    ": keepalive\n\n",
    THINKING,
    sse(1, "agent.token", {"text": "Hello"}),
    sse(2, "agent.token", {"text": " world"}),
    sse(3, "agent.done", {"final_text": "Hello world"}),
    sse(4, "turn.completed"),
]


class FakeBrain:
    """Answers POST /api/turns with ``turn_response`` and each connection to the events with the next of ``streams``."""

    def __init__(self, monkeypatch, *streams, turn_response=None, down_hosts=(), down_status=None):
        self.streams = list(streams)
        self.turn_response = turn_response or (lambda: httpx.Response(202, json=TURN))
        self.down_hosts = down_hosts
        self.down_status = down_status
        self.requests = []
        transport = httpx.MockTransport(self.handle)
        real_client = httpx.Client
        monkeypatch.setattr(oc.httpx, "Client", lambda **options: real_client(transport=transport, **options))
        monkeypatch.setattr(oc.time, "sleep", lambda seconds: None)

    def handle(self, request):
        self.requests.append(request)
        if request.url.host in self.down_hosts:
            if self.down_status:
                return httpx.Response(self.down_status, text="")
            raise httpx.ConnectError("refused", request=request)
        if request.method == "POST":
            return self.turn_response()
        stream = self.streams.pop(0)
        if isinstance(stream, Exception):
            raise stream
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join(stream))

    @property
    def hosts(self):
        return [request.url.host for request in self.requests]

    @property
    def event_requests(self):
        return [request for request in self.requests if request.method == "GET"]


def make_client(**options):
    config = BrainConfig(**{"lan_base_url": "http://lan:9080", "tunnel_base_url": "https://tunnel",
                            "project_id": "p1", **options})
    return ObrennaClient(config, agent_token="s" * 40)


def test_streams_tokens_and_returns_final_text(monkeypatch):
    brain = FakeBrain(monkeypatch, ANSWER)
    tokens = []
    result = make_client().stream_turn("hi", on_token=tokens.append)
    assert tokens == ["Hello", " world"]
    assert (result.text, result.chat_id) == ("Hello world", "c1")

    create, events = brain.requests
    assert str(create.url) == "https://tunnel/api/turns"
    assert events.url.path == "/api/turns/t1/events"
    assert all(request.headers["x-obrenna-agent-token"] == "s" * 40 for request in brain.requests)


def test_a_request_has_only_fields_obrenna_accepts(monkeypatch):
    # Obrenna answers 422 to any other field
    brain = FakeBrain(monkeypatch, ANSWER, ANSWER)
    client = make_client(orchestrator="some-model")  # in old config files; the project decides the model now
    client.stream_turn("hi")
    client.stream_turn("and then?", chat_id="c1")
    first, second = [json.loads(request.content) for request in brain.requests if request.method == "POST"]
    first_id, second_id = first.pop("client_request_id"), second.pop("client_request_id")
    assert first == {"message": "hi", "project_id": "p1", "thinking_enabled": False, "web_search": True}
    assert second == {"message": "and then?", "chat_id": "c1", "thinking_enabled": False, "web_search": True}
    assert first_id != second_id and 8 <= len(first_id) <= 128


def test_web_search_can_be_switched_off(monkeypatch):
    brain = FakeBrain(monkeypatch, ANSWER)
    make_client(web_search=False).stream_turn("hi")
    assert json.loads(brain.requests[0].content)["web_search"] is False


def test_without_a_project_nothing_is_sent(monkeypatch):
    brain = FakeBrain(monkeypatch)
    with pytest.raises(BrainUnreachable, match="project"):
        make_client(project_id="").stream_turn("hi")
    assert brain.requests == []


@pytest.mark.parametrize("down_status", [None, 530])
def test_tunnel_failure_falls_over_to_lan_with_the_same_request_id(monkeypatch, down_status):
    """Cloudflare answers 530 when the tunnel has no origin behind it: the gateway is up, so it is an HTTP status and
    not a connection error. Observed for real with alison powered off."""
    brain = FakeBrain(monkeypatch, ANSWER, down_hosts=["tunnel"], down_status=down_status)
    assert make_client().stream_turn("hi").text == "Hello world"
    assert brain.hosts == ["tunnel", "lan", "lan"]  # the answer is read where the turn was made
    request_ids = {json.loads(request.content)["client_request_id"] for request in brain.requests[:2]}
    assert len(request_ids) == 1


@pytest.mark.parametrize("status", [None, 502, 503, 504, 522, 530])
def test_every_base_down_raises_brain_unreachable(monkeypatch, status):
    """This is the signal the offline fallback keys on, so the exception type is load-bearing."""
    FakeBrain(monkeypatch, down_hosts=["tunnel", "lan"], down_status=status)
    with pytest.raises(BrainUnreachable):
        make_client().stream_turn("hi")


def test_something_else_answering_is_not_the_brain(monkeypatch):
    FakeBrain(monkeypatch, turn_response=lambda: httpx.Response(200, text="<html>a web page</html>"))
    with pytest.raises(BrainUnreachable):
        make_client().stream_turn("hi")


def test_real_server_error_is_not_retried(monkeypatch):
    """A 500 from Obrenna itself is an answer, not an outage. Retrying it against the other base would double every
    genuine failure and hide the real error, so it must propagate as-is."""
    brain = FakeBrain(monkeypatch, turn_response=lambda: httpx.Response(500, text="boom"))
    with pytest.raises(httpx.HTTPStatusError):
        make_client().stream_turn("hi")
    assert brain.hosts == ["tunnel"]


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_token_is_an_auth_error(monkeypatch, status):
    FakeBrain(monkeypatch, turn_response=lambda: httpx.Response(status, text=""))
    with pytest.raises(BrainAuthError):
        make_client().stream_turn("hi")


def test_a_dropped_connection_continues_without_repeating_anything(monkeypatch):
    everything_again = ANSWER  # even if the brain ignored the cursor
    brain = FakeBrain(monkeypatch, ANSWER[:4], httpx.ReadError("reset"), everything_again)
    tokens = []
    assert make_client().stream_turn("hi", on_token=tokens.append).text == "Hello world"
    assert tokens == ["Hello", " world"]
    assert [request.url.params["after"] for request in brain.event_requests] == ["-1", "1", "1"]


def test_a_connection_that_never_comes_back_is_an_outage(monkeypatch):
    brain = FakeBrain(monkeypatch, ANSWER[:4], *[httpx.ConnectError("off")] * 10)
    with pytest.raises(BrainUnreachable):
        make_client().stream_turn("hi")
    assert len(brain.event_requests) == 1 + 4


def test_a_reset_answer_starts_over(monkeypatch):
    FakeBrain(monkeypatch, [sse(0, "agent.token", {"text": "Wrong"}), sse(1, "agent.answer_reset"),
                            sse(2, "agent.token", {"text": "Right"}), sse(3, "turn.completed")])
    assert make_client().stream_turn("hi").text == "Right"


@pytest.mark.parametrize("ending, expected", [
    ([sse(0, "turn.failed", {"code": "x", "detail": "no such model"})], "no such model"),
    ([sse(0, "agent.error", {"message": "out of memory"}), sse(1, "turn.failed")], "out of memory"),
    ([sse(0, "turn.cancelled")], "cancelled"),
])
def test_a_failed_turn_is_an_error_and_not_an_answer(monkeypatch, ending, expected):
    FakeBrain(monkeypatch, ending)
    with pytest.raises(RuntimeError, match=expected) as raised:
        make_client().stream_turn("hi")
    assert not isinstance(raised.value, BrainUnreachable)


def test_an_error_the_brain_recovered_from_is_not_fatal(monkeypatch):
    FakeBrain(monkeypatch, [sse(0, "agent.error", {"message": "retrying", "recoverable": True}),
                            sse(1, "agent.done", {"final_text": "Fine"}), sse(2, "turn.completed")])
    assert make_client().stream_turn("hi").text == "Fine"
