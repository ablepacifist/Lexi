"""The second check on the wake word: a show once scored 0.99 as "hey jarvis", and Lexi sent its words to the brain."""
from types import SimpleNamespace

import pytest

from lexi import pipeline as pipeline_module
from lexi.config import EngineConfig, LexiConfig
from lexi.engines.registry import build_engines
from lexi.engines.wake_check import WakeCheck, heard_wake_word
from lexi.pipeline import VoicePipeline

SPEECH_SERVER = "http://speech-server"


class FakeSpeechServer:
    def __init__(self, transcript="", problem=None):
        self.transcript = transcript
        self.problem = problem
        self.sounds = []

    def transcribe_remotely(self, pcm, sample_rate, timeout, *, profile, vocabulary):
        assert (profile, vocabulary) == ("wake_word", "hey jarvis")
        self.sounds.append(pcm)
        if self.problem:
            raise self.problem
        return self.transcript


def check_after_wake(server):
    wake_check = WakeCheck(server, "hey jarvis", 16000)
    wake_check.add_audio_frame(b"sound")
    wake_check.start()
    return wake_check


# What Whisper really wrote for a spoken "hey jarvis"
@pytest.mark.parametrize("transcript", [
    "Hey Jarvis", "Hey, Jarvis!", "Hey, Jardis.", "Hey, Jorvis", "H. Orvis", "to pay Jarvis.",
    "for 10 gold pieces. Hey Jarvis, pop.",
])
def test_the_wake_word_is_recognised_however_it_is_spelled(transcript):
    assert heard_wake_word(transcript, "hey jarvis")


@pytest.mark.parametrize("transcript", [
    "", "...", "Even if they are a true believer in immigration enforcement", "And the last thing for Nebula, man",
    "The goblin arrives with the harvest", "Hey there, what service is this?", "Hey Travis",
])
def test_other_speech_is_not_the_wake_word(transcript):
    assert not heard_wake_word(transcript, "hey jarvis")


def test_a_wake_counts_when_the_speech_server_is_off():
    assert check_after_wake(FakeSpeechServer(problem=OSError("connection refused"))).is_confirmed()


def test_only_the_last_second_is_sent():
    server = FakeSpeechServer("hey jarvis")
    wake_check = WakeCheck(server, "hey jarvis", 16000)
    for number in range(100):
        wake_check.add_audio_frame(bytes([number]))
    wake_check.start()
    assert wake_check.is_confirmed()
    assert server.sounds == [bytes(range(85, 100))]


def test_a_failed_check_does_not_carry_over_to_the_next_wake():
    server = FakeSpeechServer("And the last thing for Nebula")
    wake_check = check_after_wake(server)
    assert not wake_check.is_confirmed()
    server.transcript = "hey jarvis"
    wake_check.start()
    assert wake_check.is_confirmed()


def test_the_check_needs_the_remote_speech_server_and_can_be_switched_off():
    assert build_engines(EngineConfig(stt_remote_url=SPEECH_SERVER)).wake_check is not None
    assert build_engines(EngineConfig()).wake_check is None
    assert build_engines(EngineConfig(stt_remote_url=SPEECH_SERVER, wake_check_word="")).wake_check is None


# ── in a voice turn ──────────────────────────────────────────────────────────

class FakeMedia:
    enabled = True
    is_playing = True

    def pause(self):
        self.is_playing = False

    def resume(self):
        self.is_playing = True


class FakeRecorder:
    is_open = True
    is_paused = False

    def __init__(self):
        self.spoken = []

    def add_spoken_text(self, text):
        self.spoken.append(text)


def voice_turn(monkeypatch, heard_by_check, command, *, recorder=None, media=None):
    """One turn; returns what was transcribed and what reached the brain."""
    transcribed, asked = [], []

    def transcribe(pcm, sample_rate):
        transcribed.append(command)
        return command

    engines = SimpleNamespace(stt=SimpleNamespace(transcribe=transcribe), tts=None, vad=None)
    pipeline = VoicePipeline(LexiConfig(), None, SimpleNamespace(account_id=lambda: "owner"), engines=engines,
                             media=media, recorder=recorder)
    monkeypatch.setattr(pipeline_module.audio, "record_until_silence", lambda sample_rate, vad: b"pcm")
    monkeypatch.setattr(pipeline, "run_text_turn", lambda text, speak: asked.append(text) or "reply")
    pipeline.run_voice_turn(wake_check=check_after_wake(FakeSpeechServer(heard_by_check)))
    return transcribed, asked


def test_a_confirmed_wake_is_answered(monkeypatch):
    _, asked = voice_turn(monkeypatch, "Hey Jarvis", "what's the capital of Norway")
    assert asked == ["what's the capital of Norway"]


def test_a_false_wake_is_dropped_and_the_music_goes_on(monkeypatch):
    media = FakeMedia()
    transcribed, asked = voice_turn(monkeypatch, "no job is worth that", "And the last thing for Nebula", media=media)
    assert transcribed == [] and asked == []
    assert media.is_playing


def test_a_false_wake_during_a_recording_keeps_its_words_but_is_not_a_command(monkeypatch):
    recorder = FakeRecorder()
    _, asked = voice_turn(monkeypatch, "I search the chest", "then we end the session", recorder=recorder)
    assert recorder.spoken == ["then we end the session"]
    assert asked == [] and recorder.is_open
