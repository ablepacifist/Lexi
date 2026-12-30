"""Lights that follow the Pi's music: the phrases, what Lexicon is told, and asking mpv."""
import json
import socket
import threading
from types import SimpleNamespace

import pytest

from lexi import pipeline as pipemod
from lexi.config import IdentityConfig, LexiConfig
from lexi.light_sync import LightSync, match_light_sync_intent
from lexi.media import MediaError, MediaPlayer
from lexi.pipeline import VoicePipeline


@pytest.mark.parametrize("said, wanted", [
    ("Sync the lights to the music.", True),
    ("Hey Jarvis, start syncing the lights", True),
    ("sink the lights with the music", True),
    ("turn on music light sync", True),
    ("can you turn the light sync on", True),
    ("Stop syncing the lights.", False),
    ("turn off the light sync", False),
    ("turn the music sync off please", False),
    ("don't sync the lights", False),
    ("unsync the lights", False),
    ("turn on the sink light", None),
    ("turn off the lights", None),
    ("stop the music", None),
    ("play sync by the lights", None),
    ("are the lights in sync", None),
    ("sync my phone", None),
])
def test_phrases(said, wanted):
    assert match_light_sync_intent(said) is wanted


class FakeMedia:
    def __init__(self):
        self.playing = None
        self.sent = []
        self.fails = False

    def now_playing(self):
        return self.playing

    def lexicon_send(self, method, path, body=None):
        self.sent.append((method, path, body))
        if self.fails:
            raise MediaError("403")


def make_sync():
    media, now = FakeMedia(), [1000.0]
    sync = LightSync(media, clock=lambda: now[0])

    def after(seconds, playing):
        """What Lexicon is told when this is what plays, so many seconds later."""
        now[0] += seconds
        media.playing, media.sent = playing, []
        sync.check()
        return [(body["mediaId"], body["positionSeconds"], body["playing"]) for _, _, body in media.sent]
    return media, sync, after


def test_lexicon_hears_about_changes_and_now_and_then_in_between():
    media, _, after = make_sync()
    assert after(1, None) == []
    assert after(1, (7, 0.2)) == [(7, 0.2, True)]
    assert media.sent[0][:2] == ("POST", "/api/lights/playback")
    assert media.sent[0][2]["deviceId"] == "lexi"
    assert after(1, (7, 1.2)) == []
    assert after(1, (7, 1.5)) == [(7, 1.5, True)]           # it had to load, so it is behind
    assert after(1, (8, 0.0)) == [(8, 0.0, True)]           # skipped
    assert after(9, (8, 9.0)) == []
    assert after(1, (8, 10.0)) == [(8, 10.0, True)]
    assert after(1, None) == [(8, 10.0, False)]             # paused while someone talks to Lexi
    assert after(1, None) == []


def test_a_refusal_is_not_repeated_every_second():
    media, _, after = make_sync()
    media.fails = True
    assert len(after(1, (7, 0.0))) == 1
    assert after(1, (7, 1.0)) == []
    media.fails = False
    assert after(30, (7, 31.0)) == [(7, 31.0, True)]


def test_a_voice_turn_switches_the_sync_and_leaves_lights_and_music_alone(monkeypatch):
    said = ["Turn off the light sync."]
    media = FakeMedia()
    engines = SimpleNamespace(
        stt=SimpleNamespace(transcribe=lambda pcm, sr: said[0]), tts=None, vad=None, wake=None)
    pipe = VoicePipeline(LexiConfig(), None, SimpleNamespace(account_id=lambda: "acct"),
                         engines=engines, light_sync=LightSync(media))
    monkeypatch.setattr(pipemod.audio, "record_until_silence", lambda sr, vad: b"pcm")
    spoken = []
    monkeypatch.setattr(pipe, "speak_sentence", spoken.append)

    pipe.run_voice_turn()
    assert media.sent == [("DELETE", "/api/lights/show", None)]
    said[0] = "Sync the lights to the music."
    pipe.run_voice_turn()
    assert media.sent[1] == ("PUT", "/api/lights/show", {
        "mode": "PLAYBACK", "groupName": "all", "deviceId": "lexi", "deviceName": "Lexi Pi"})
    media.fails = True
    pipe.run_voice_turn()
    assert spoken == ["Okay, the lights stopped following the music.", "Okay, the lights follow my music.",
                      "Sorry, I couldn't change the light sync."]


def player_that_answers(monkeypatch, answer):
    player = MediaPlayer(IdentityConfig())
    monkeypatch.setattr(MediaPlayer, "is_playing", property(lambda self: True))
    monkeypatch.setattr(player, "_ask", lambda *properties: answer)
    return player


@pytest.mark.parametrize("answer, expected", [
    (["http://lexicon/api/media/stream/42", 12.5, False], (42, 12.5)),
    (["http://lexicon/api/media/stream/42", 12.5, True], None),
    (["http://lexicon/api/media/stream/42", None, False], None),    # still loading
    (None, None),
])
def test_what_can_be_heard_right_now(monkeypatch, answer, expected):
    assert player_that_answers(monkeypatch, answer).now_playing() == expected


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="mpv's socket needs Linux")
def test_mpv_is_asked_over_its_socket(tmp_path):
    player = MediaPlayer(IdentityConfig())
    player._ipc_path = str(tmp_path / "mpv.sock")
    assert player._ask("path") is None      # mpv is only just starting
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(player._ipc_path)
    server.listen()

    def answer():
        connection, _ = server.accept()
        with connection, connection.makefile("rw") as lines:
            asked = [json.loads(lines.readline()) for _ in range(2)]
            lines.write('{"event":"playback-restart"}\n')
            for request in reversed(asked):
                lines.write(json.dumps({"request_id": request["request_id"], "error": "success",
                                        "data": request["command"][1].upper()}) + "\n")
    threading.Thread(target=answer, daemon=True).start()
    assert player._ask("path", "time-pos") == ["PATH", "TIME-POS"]
    server.close()
