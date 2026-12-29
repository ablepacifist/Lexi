"""Weather questions about the player's own weather place are answered by Lexicon, not the brain. No network: the
media player (which holds the Lexicon sign-in) is a fake."""
from types import SimpleNamespace

import pytest

from lexi import pipeline as pipemod
from lexi.config import LexiConfig
from lexi.media import MediaError
from lexi.pipeline import VoicePipeline
from lexi.weather import is_local_weather_question, spoken_weather


@pytest.mark.parametrize("question", [
    "what's the weather",
    "What’s the weather like tomorrow?",
    "is it going to snow tomorrow",
    "will it rain this weekend",
    "do I need an umbrella today",
    "how cold is it outside",
    "what's the forecast for Friday night",
    "hey jarvis what is the temperature",
])
def test_weather_questions_without_a_place_are_local(question):
    assert is_local_weather_question(question)


@pytest.mark.parametrize("question", [
    "what's the weather in Chicago",
    "will it snow in Denver tomorrow",
    "play rain on me",                      # not only weather words
    "tell me a joke",
    "what time is it",
])
def test_other_questions_are_not(question):
    assert not is_local_weather_question(question)


class FakeMedia:
    enabled = True
    is_playing = False

    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.asked = answer, error, []

    def lexicon_json(self, path, params=None):
        self.asked.append((path, params))
        if self.error:
            raise self.error
        return self.answer

    def resume(self):
        pass

    def stop(self):
        pass


def test_the_spoken_answer_is_lexicons_text():
    media = FakeMedia({"success": True, "enabled": True, "text": "In Minneapolis it's 39 degrees and cloudy."})
    assert spoken_weather(media.lexicon_json, "what's the weather") == "In Minneapolis it's 39 degrees and cloudy."
    assert media.asked == [("/api/weather/spoken", {"question": "what's the weather"})]


def test_the_brain_answers_when_weather_is_off_or_lexicon_is_away():
    assert spoken_weather(FakeMedia({"success": True, "enabled": False, "text": "Weather is turned off."}).lexicon_json, "weather") is None
    assert spoken_weather(FakeMedia(error=MediaError("unreachable")).lexicon_json, "weather") is None
    assert spoken_weather(FakeMedia(None).lexicon_json, "weather") is None


class Brain:
    def __init__(self):
        self.asked = []

    def stream_turn(self, text, chat_id=None, on_token=None, on_event=None):
        self.asked.append(text)
        on_token("The brain answered.")
        return SimpleNamespace(text="The brain answered.", chat_id="chat")


class Ident:
    def account_id(self):
        return "acct"


def build(monkeypatch, said, media):
    engines = SimpleNamespace(stt=SimpleNamespace(transcribe=lambda pcm, sr: said), tts=None, vad=None, wake=None)
    brain = Brain()
    pipe = VoicePipeline(LexiConfig(), brain, Ident(), engines=engines, media=media)
    monkeypatch.setattr(pipemod.audio, "record_until_silence", lambda sr, vad: b"pcm")
    spoken = []
    monkeypatch.setattr(pipe, "speak_sentence", lambda sentence: spoken.append(sentence))
    return pipe, brain, spoken


def test_a_weather_question_is_spoken_without_the_brain(monkeypatch):
    media = FakeMedia({"success": True, "enabled": True, "text": "Snow likely tomorrow."})
    pipe, brain, spoken = build(monkeypatch, "will it snow tomorrow", media)
    assert pipe.run_voice_turn() == "Snow likely tomorrow."
    assert spoken == ["Snow likely tomorrow."]
    assert brain.asked == []


def test_the_brain_still_answers_when_lexicon_cannot(monkeypatch):
    pipe, brain, spoken = build(monkeypatch, "will it snow tomorrow", FakeMedia(error=MediaError("unreachable")))
    assert pipe.run_voice_turn() == "The brain answered."
    assert brain.asked == ["will it snow tomorrow"]


def test_a_place_named_in_the_question_goes_to_the_brain(monkeypatch):
    media = FakeMedia({"success": True, "enabled": True, "text": "unused"})
    pipe, brain, _ = build(monkeypatch, "what's the weather in Chicago", media)
    pipe.run_voice_turn()
    assert media.asked == [] and brain.asked == ["what's the weather in Chicago"]
