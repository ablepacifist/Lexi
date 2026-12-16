"""Spoken timers: what people say, keeping the timers, ringing, and the voice turn around it."""
import json
from types import SimpleNamespace

import pytest

from lexi import pipeline as pipeline_module
from lexi.config import LexiConfig
from lexi.pipeline import VoicePipeline
from lexi.session import State
from lexi.timers import TimerRinger, TimerStore
from lexi.timers.durations import speak_duration
from lexi.timers.ringer import make_chime
from lexi.timers.timer_intents import TimerIntent, is_silence_request, match_timer_intent


# ── what people say ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("said, seconds, name", [
    ("Set a timer for 10 minutes.", 600, ""),
    ("set a ten minute timer", 600, ""),
    ("Hey Jarvis, set a timer for 90 seconds please", 90, ""),
    ("a timer for five minutes", 300, ""),                      # the first word is often cut off
    ("10 minute timer", 600, ""),
    ("set a timer for twenty five minutes", 1500, ""),
    ("set a timer for one hundred and twenty seconds", 120, ""),
    ("set a timer for 2.5 minutes", 150, ""),
    ("set a timer for half an hour", 1800, ""),
    ("set a timer for an hour and a half", 5400, ""),
    ("set a timer for one and a half hours", 5400, ""),
    ("timer for 1 hour and 20 minutes", 4800, ""),
    ("Set a pasta timer for 8 minutes.", 480, "pasta"),
    ("Set an 8-minute timer for the pasta", 480, "pasta"),
    ("set a timer for pasta for eight minutes", 480, "pasta"),
    ("set a timer for 5 minutes for the chicken wings", 300, "chicken wings"),
    ("Set a timer called eggs for 6 min", 360, "eggs"),
])
def test_setting_a_timer(said, seconds, name):
    assert match_timer_intent(said, False) == TimerIntent("set", seconds, name)


@pytest.mark.parametrize("said, expected", [
    ("set a timer", TimerIntent("set")),
    ("cancel the timer", TimerIntent("cancel")),
    ("stop the pasta timer", TimerIntent("cancel", name="pasta")),
    ("cancel the timer for the pasta", TimerIntent("cancel", name="pasta")),
    ("cancel the 10 minute timer", TimerIntent("cancel", 600)),
    ("cancel all of my timers", TimerIntent("cancel", every=True)),
    ("cancel my timers", TimerIntent("cancel", every=True)),
    ("How much time is left on my timer?", TimerIntent("remaining")),
    ("how long is left on the pasta timer", TimerIntent("remaining", name="pasta")),
    ("what timers are running", TimerIntent("remaining")),
])
def test_cancelling_and_asking(said, expected):
    assert match_timer_intent(said, True) == expected


def test_how_long_is_left_is_about_a_timer_only_when_there_is_one():
    assert match_timer_intent("how long is left", True) == TimerIntent("remaining")
    assert match_timer_intent("how long is left on the pasta", True) == TimerIntent("remaining", name="pasta")
    assert match_timer_intent("how long is left", False) is None


@pytest.mark.parametrize("said", [
    "what is the best timer for 10 minutes", "how does an egg timer work", "what is a timer", "stop the music", "stop",
    "how long is a football game", "how long", "set the lights to blue", "i have 10 minutes left", "play timer",
])
def test_everything_else_is_left_alone(said):
    assert match_timer_intent(said, True) is None


def test_silence_requests():
    assert all(is_silence_request(said) for said in ("Stop.", "okay stop", "thank you", "stop the timer", "turn it off"))
    assert not any(is_silence_request(said) for said in ("play jazz", "stop the music", "cancel all timers", ""))


@pytest.mark.parametrize("seconds, spoken", [
    (1, "1 second"), (90, "1 minute and 30 seconds"), (599, "9 minutes and 59 seconds"), (610, "10 minutes"),
    (3600, "1 hour"), (4810, "1 hour and 20 minutes"), (7170, "2 hours"), (0.2, "1 second"),
])
def test_speaking_durations(seconds, spoken):
    assert speak_duration(seconds) == spoken


# ── keeping them ─────────────────────────────────────────────────────────────
class Clock:
    def __init__(self):
        self.time = 1_000_000.0

    def __call__(self):
        return self.time


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return TimerStore(tmp_path / "logs" / "timers.json", clock)


def test_timers_survive_a_restart(store, clock, tmp_path):
    store.add(600, "pasta")
    store.add(60)
    again = TimerStore(tmp_path / "logs" / "timers.json", clock)
    assert [timer.label for timer in again.timers] == ["1 minute timer", "pasta timer"]


def test_a_finished_timer_is_returned_once(store, clock):
    store.add(60)
    assert store.take_due() == []
    clock.time += 60
    assert len(store.take_due()) == 1
    assert store.take_due() == []


def test_a_timer_that_ended_long_ago_is_dropped(store, clock):
    store.add(60)
    clock.time += 2 * 3600
    assert store.take_due() == [] and store.timers == []


@pytest.mark.parametrize("content", ["", "not json", "[{\"wrong\": 1}]", "5"])
def test_a_damaged_file_does_not_stop_lexi(tmp_path, content):
    path = tmp_path / "timers.json"
    path.write_text(content)
    assert TimerStore(path).timers == []


def test_a_name_that_was_heard_slightly_wrong_still_finds_its_timer(store):
    store.add(60, "pasta")
    assert len(store.find("pastor")) == 1
    assert store.find("eggs") == []


# ── the ringing ──────────────────────────────────────────────────────────────
class FakeStream:
    def __init__(self, callback):
        self.callback, self.closed = callback, False

    def close(self):
        self.closed = True

    def sound(self, size=3200):
        out = bytearray(size)
        self.callback(memoryview(out), size // 2, None, None)
        return bytes(out)


class FakeSpeakers:
    """Stands in for opening the audio device, and counts what was left open."""

    def __init__(self):
        self.streams = []

    def __call__(self, callback):
        self.streams.append(FakeStream(callback))
        return self.streams[-1]

    @property
    def open_streams(self):
        return [stream for stream in self.streams if not stream.closed]


def test_the_chime_repeats_and_is_quiet_while_it_may_not_sound():
    speakers, allowed = FakeSpeakers(), [True]
    ringer = TimerRinger(lambda: allowed[0], 300, open_stream=speakers)
    ringer.start()
    stream, chime = speakers.streams[0], make_chime()
    assert stream.sound(len(chime) + 1000) == chime + chime[:1000]
    allowed[0] = False
    assert stream.sound() == bytes(3200)
    allowed[0] = True
    assert stream.sound() == chime[:3200]  # from the start again


def test_starting_twice_leaves_one_stream_open():
    speakers = FakeSpeakers()
    ringer = TimerRinger(lambda: True, 300, open_stream=speakers)
    ringer.start()
    ringer.start()
    assert len(speakers.open_streams) == 1
    ringer.stop()
    assert not speakers.open_streams and not ringer.is_ringing


# ── the voice turn ───────────────────────────────────────────────────────────
class FakeMedia:
    enabled = True

    def __init__(self, playing):
        self.is_playing, self.is_paused, self.stopped = playing, False, False

    def pause(self):
        self.is_paused = True

    def resume(self):
        self.is_paused = False

    def stop(self):
        self.is_playing, self.stopped = False, True


class Brain:
    def stream_turn(self, text, **_):
        return SimpleNamespace(text=f"brain: {text}", chat_id="c")


class Lexi:
    """A pipeline with a fake microphone, speaker, clock and music player."""

    def __init__(self, monkeypatch, store, clock, playing=False):
        self.spoken, self.heard, self.clock, self.store = [], "", clock, store
        config = LexiConfig()
        config.engines.audio_shared = True
        self.media, self.speakers = FakeMedia(playing), FakeSpeakers()
        engines = SimpleNamespace(vad=None, stt=SimpleNamespace(transcribe=lambda *_: self.heard))
        monkeypatch.setattr(pipeline_module.audio, "record_until_silence", lambda *_: b"")
        self.pipeline = VoicePipeline(
            config, Brain(), SimpleNamespace(account_id=lambda: "a"), engines=engines, media=self.media, timers=store,
            ringer=TimerRinger(lambda: self.pipeline.session.state == State.IDLE, 300, self.speakers, clock))
        monkeypatch.setattr(self.pipeline, "speak_sentence", self.spoken.append)

    def say(self, text, false_wake=False):
        self.heard = text
        return self.pipeline.run_voice_turn(wake_check=SimpleNamespace(is_confirmed=lambda: not false_wake))

    def wait(self, seconds):
        self.clock.time += seconds
        self.pipeline._ring_finished_timers()

    @property
    def rings(self):
        return len(self.speakers.open_streams) == 1


@pytest.fixture
def lexi(monkeypatch, store, clock):
    return Lexi(monkeypatch, store, clock)


@pytest.fixture
def lexi_with_music(monkeypatch, store, clock):
    return Lexi(monkeypatch, store, clock, playing=True)


def test_a_timer_from_start_to_finish(lexi):
    assert lexi.say("set a pasta timer for 8 minutes") == "Pasta timer set for 8 minutes."
    lexi.wait(120)
    assert not lexi.rings
    assert lexi.say("how long is left") == "6 minutes left on your pasta timer."
    lexi.wait(360)
    assert lexi.rings and lexi.spoken[-1] == "Your pasta timer is done."
    assert lexi.say("stop") == ""
    assert not lexi.rings


def test_music_is_quiet_while_the_timer_rings_and_goes_on_afterwards(lexi_with_music):
    lexi = lexi_with_music
    lexi.say("set a timer for 1 minute")
    assert not lexi.media.is_paused
    lexi.wait(60)
    assert lexi.rings and lexi.media.is_paused
    lexi.say("stop")
    assert not lexi.rings and not lexi.media.is_paused and not lexi.media.stopped


def test_a_false_wake_does_not_stop_the_ringing(lexi_with_music):
    lexi = lexi_with_music
    lexi.say("set a timer for 1 minute")
    lexi.wait(60)
    lexi.say("some show on the television", false_wake=True)
    assert lexi.rings and lexi.media.is_paused
    assert any(lexi.speakers.open_streams[0].sound())  # and it can be heard again


def test_a_question_also_stops_the_ringing(lexi):
    lexi.say("set a timer for 1 minute")
    lexi.wait(60)
    assert lexi.say("how far away is the moon") == "brain: how far away is the moon"
    assert not lexi.rings


def test_nobody_home(lexi_with_music):
    lexi = lexi_with_music
    lexi.say("set a timer for 1 minute")
    lexi.wait(60)
    lexi.wait(299)
    assert lexi.rings
    lexi.wait(2)
    assert not lexi.rings and not lexi.media.is_paused


def test_cancelling(lexi):
    assert lexi.say("cancel the timer") == "You don't have any timers."
    lexi.say("set a timer for 8 minutes")
    lexi.say("set a pasta timer for 10 minutes")
    assert lexi.say("cancel the timer") == \
        "You have an 8 minute timer and a pasta timer. Say which one, or say cancel all timers."
    assert lexi.say("cancel the egg timer") == \
        "I don't have a timer for egg. You have an 8 minute timer and a pasta timer."
    assert lexi.say("cancel the pasta timer") == "Okay, I cancelled your pasta timer."
    assert lexi.say("cancel all timers") == "Okay, I cancelled your 8 minute timer."
    lexi.wait(3600)
    assert not lexi.rings


def test_cancelling_the_one_that_rings_leaves_the_others(lexi):
    lexi.say("set a pasta timer for 1 minute")
    lexi.say("set an egg timer for 5 minutes")
    lexi.wait(60)
    assert lexi.say("cancel the pasta timer") == "Okay."
    assert not lexi.rings
    lexi.wait(240)
    assert lexi.rings and lexi.spoken[-1] == "Your egg timer is done."


def test_two_at_once_and_one_that_ended_while_lexi_was_off(lexi):
    lexi.say("set a pasta timer for 1 minute")
    lexi.say("set an egg timer for 1 minute")
    lexi.wait(60)
    assert lexi.spoken[-1] == "Your pasta timer and egg timer are done."
    lexi.say("stop")
    lexi.say("set a rice timer for 1 minute")
    lexi.wait(360)
    assert lexi.spoken[-1] == "Your rice timer finished 5 minutes ago."


def test_lengths_that_make_no_timer(lexi):
    assert lexi.say("set a timer").startswith("For how long?")
    assert lexi.say("set a timer for 25 hours") == "Sorry, a timer can't be longer than 24 hours."
    assert lexi.store.timers == []


def test_only_lexis_own_fields_are_saved(store, tmp_path):
    store.add(60, "pasta")
    saved = json.loads((tmp_path / "logs" / "timers.json").read_text())
    assert saved == [{"ends_at": 1_000_060.0, "seconds": 60, "name": "pasta"}]
