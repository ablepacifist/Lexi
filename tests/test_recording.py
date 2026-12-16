"""Long recordings: from microphone frames to a summary in Lexicon. No hardware, no network, no brain."""
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from lexi import pipeline as pipeline_module
from lexi.config import LexiConfig, RecordingConfig
from lexi.intents import match_recording_intent
from lexi.obrenna_client import BrainUnreachable
from lexi.pipeline import VoicePipeline
from lexi.recording import build_recorder, lexicon_client, transcriber
from lexi.recording.lexicon_client import (
    LexiconRecordingClient, LexiconUnavailable, RecordingNotFound, RequestRefused)
from lexi.recording.recorder import Recorder
from lexi.recording.recording_types import DND_SESSION
from lexi.recording.storage import ENDED, PAUSED, RECORDING, RecordingStorage
from lexi.recording.summarizer import RecordingSummarizer, split_into_parts
from lexi.recording.transcriber import AudioRejected, RecordingTranscriber, TranscriptionUnavailable
from lexi.recording.uploader import RecordingUploader

SAMPLE_RATE = 16000
FRAME_SECONDS = 0.08
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_SECONDS)
SPEECH = b"\x01\x00" * FRAME_SAMPLES
SILENCE = b"\x00\x00" * FRAME_SAMPLES


class FakeVoiceActivityDetector:
    def is_speech(self, window, sample_rate):
        assert len(window) == int(sample_rate * 0.02) * 2, "the real detector only accepts 10, 20 or 30 ms"
        return window[0] == 1


class FakeClock:
    def __init__(self):
        self.now = time.time()

    def __call__(self):
        return self.now


class FakeTranscriber:
    def __init__(self):
        self.vocabularies = []
        self.problem = None

    def transcribe(self, audio, vocabulary):
        if self.problem:
            raise self.problem
        self.vocabularies.append(vocabulary)
        return f"{len(audio) / 2 / SAMPLE_RATE:.0f} seconds of talk"


class FakeLexicon:
    def __init__(self):
        self.calls = []
        self.segments = []
        self.problem = None
        self.awaiting_summary = []
        self.summaries = {}
        self.summary_errors = {}

    def _call(self, *call):
        if self.problem:
            raise self.problem
        self.calls.append(call)

    def start_recording(self, type_name, recorder_key, started_at):
        self._call("start", type_name, recorder_key)
        return {"recordingId": 7, "vocabulary": "Blackmoor, Strahd"}

    def add_transcript_segment(self, recording_id, sequence_number, seconds_from_start, text):
        self._call("segment", sequence_number)
        self.segments.append((sequence_number, seconds_from_start, text))

    def pause_recording(self, recording_id):
        self._call("pause", recording_id)

    def resume_recording(self, recording_id):
        self._call("resume", recording_id)

    def end_recording(self, recording_id, ended_at):
        self._call("end", recording_id)

    def next_awaiting_summary(self):
        self._call("next")
        return self.awaiting_summary[0] if self.awaiting_summary else None

    def save_summary(self, recording_id, summary):
        self.awaiting_summary.pop(0)
        self.summaries[recording_id] = summary

    def report_summary_error(self, recording_id, error_message):
        self.awaiting_summary.pop(0)
        self.summary_errors[recording_id] = error_message


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def storage(tmp_path):
    return RecordingStorage(tmp_path / "recordings")


@pytest.fixture
def recorder(storage, clock):
    return make_recorder(storage, clock)


def make_recorder(storage, clock, **limits):
    config = RecordingConfig(**{"min_free_disk_gb": 0.0, **limits})
    return Recorder(config, storage, FakeVoiceActivityDetector(), SAMPLE_RATE, clock=clock)


def listen(recorder, clock, frame, seconds):
    for _ in range(round(seconds / FRAME_SECONDS)):
        clock.now += FRAME_SECONDS
        recorder.add_audio_frame(frame)


def segment_seconds(folder):
    return [segment.path.stat().st_size / 2 / SAMPLE_RATE for segment in folder.segment_files()]


# ── the words that control it ────────────────────────────────────────────────

@pytest.mark.parametrize("said, action", [
    ("start the session", "start"),
    ("Hey Jarvis, start the session.", "start"),
    ("start the D&D session", "start"),
    ("start a new DND session", "start"),
    ("begin our D and D game", "start"),
    ("start recording the session", "start"),
    ("start recording", "start"),
    ("record the session", "start"),
    ("record our dungeons and dragons game", "start"),
    ("pause the session", "pause"),
    ("pause recording", "pause"),
    ("resume the session", "resume"),
    ("continue the recording", "resume"),
    ("end the session", "end"),
    ("stop the D&D session", "end"),
    ("stop recording", "end"),
    ("finish the session", "end"),
    ("And the session.", "end"),  # what Whisper often hears for "end the session"
    ("end of the session.", "end"),
])
def test_recording_commands(said, action):
    assert match_recording_intent(said) == action


@pytest.mark.parametrize("said", [
    "stop", "pause", "stop the music", "start the playlist", "play the recording of our session", "stop it",
    "start the live stream", "resume", "turn off the lamp", "how long was the session",
    "let's start the session with a fight", "at the end of the session we were in a cave",
])
def test_other_sentences_do_not_touch_the_recording(said):
    assert match_recording_intent(said) is None


# ── cutting the audio ────────────────────────────────────────────────────────

def test_a_segment_is_cut_at_the_first_pause_after_the_minimum(recorder, storage, clock):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 10)
    listen(recorder, clock, SILENCE, 2)  # too early to cut here
    listen(recorder, clock, SPEECH, 18)
    listen(recorder, clock, SILENCE, 1)
    recorder.wait_for_disk()
    [folder] = storage.folders()
    [seconds] = segment_seconds(folder)
    assert 30.5 < seconds < 31


def test_a_segment_is_cut_at_the_maximum_when_nobody_pauses(recorder, storage, clock):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 85)
    recorder.wait_for_disk()
    [folder] = storage.folders()
    assert segment_seconds(folder) == pytest.approx([40, 40], abs=0.1)
    assert [segment.seconds_from_start for segment in folder.segment_files()] == [0, 40]


def test_no_audio_is_lost_between_segments(recorder, storage, clock):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 100)
    recorder.end()
    recorder.wait_for_disk()
    [folder] = storage.folders()
    assert sum(segment_seconds(folder)) == pytest.approx(100)


def test_silence_is_not_saved(recorder, storage, clock):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SILENCE, 120)
    recorder.wait_for_disk()
    [folder] = storage.folders()
    assert folder.segment_files() == []


def test_nothing_is_recorded_before_the_start_while_paused_or_after_the_end(recorder, storage, clock):
    listen(recorder, clock, SPEECH, 50)
    assert storage.folders() == []
    recorder.start(DND_SESSION)
    recorder.pause()
    listen(recorder, clock, SPEECH, 50)
    recorder.add_spoken_text("a private word")
    recorder.wait_for_disk()
    [folder] = storage.folders()
    assert folder.segment_files() == []
    assert folder.read_recording_state().state == PAUSED
    recorder.resume()
    listen(recorder, clock, SPEECH, 5)
    recorder.end()
    listen(recorder, clock, SPEECH, 50)
    recorder.wait_for_disk()
    assert segment_seconds(folder) == pytest.approx([5], abs=0.1)
    assert folder.read_recording_state().state == ENDED


def test_spoken_text_keeps_its_place_between_the_audio(recorder, storage, clock):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 5)
    recorder.add_spoken_text(" I ask the innkeeper about the ruins. ")
    listen(recorder, clock, SPEECH, 5)
    recorder.end()
    recorder.wait_for_disk()
    segments = storage.folders()[0].segment_files()
    assert [segment.is_text for segment in segments] == [False, True, False]
    assert segments[1].path.read_text(encoding="utf-8") == "I ask the innkeeper about the ruins."


# ── ending by itself ─────────────────────────────────────────────────────────

def test_it_ends_after_a_long_silence_and_says_so_once(storage, clock):
    recorder = make_recorder(storage, clock, end_after_silence_minutes=2)
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 30)
    listen(recorder, clock, SILENCE, 100)
    assert recorder.is_open
    listen(recorder, clock, SILENCE, 60)
    assert not recorder.is_open
    assert "haven't heard anyone" in recorder.take_announcement()
    assert recorder.take_announcement() is None


def test_it_ends_at_the_time_limit_even_while_paused(storage, clock):
    recorder = make_recorder(storage, clock, max_hours=1)
    recorder.start(DND_SESSION)
    recorder.pause()
    clock.now += 3601
    recorder.add_audio_frame(SILENCE)
    assert not recorder.is_open
    assert "time limit" in recorder.take_announcement()


def test_it_ends_before_the_disk_is_full(storage, clock, monkeypatch):
    recorder = make_recorder(storage, clock, min_free_disk_gb=2.0)
    monkeypatch.setattr(storage, "free_bytes", lambda: 3 * 1024 ** 3)
    recorder.start(DND_SESSION)
    monkeypatch.setattr(storage, "free_bytes", lambda: 1024 ** 3)
    listen(recorder, clock, SPEECH, 41)
    assert not recorder.is_open
    assert "storage" in recorder.take_announcement()


# ── restarting in the middle ─────────────────────────────────────────────────

def test_a_restart_continues_the_recording_with_higher_numbers(recorder, storage, clock):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 85)
    recorder.wait_for_disk()
    [folder] = storage.folders()
    last_number = folder.segment_files()[-1].sequence_number

    clock.now += 60
    restarted = make_recorder(storage, clock)
    assert restarted.is_open and restarted.recording_type is DND_SESSION
    listen(restarted, clock, SPEECH, 41)
    restarted.wait_for_disk()
    assert len(storage.folders()) == 1
    assert folder.segment_files()[-1].sequence_number > last_number


def test_a_restart_long_after_the_last_sound_ends_the_recording(recorder, storage, clock):
    recorder.start(DND_SESSION)
    recorder.wait_for_disk()
    clock.now += 5 * 3600
    restarted = make_recorder(storage, clock)
    restarted.wait_for_disk()
    assert not restarted.is_open
    state = storage.folders()[0].read_recording_state()
    assert state.state == ENDED
    assert state.ended_at < clock.now - 4 * 3600


def test_a_paused_recording_is_still_paused_after_a_restart(recorder, storage, clock):
    recorder.start(DND_SESSION)
    recorder.pause()
    recorder.wait_for_disk()
    assert make_recorder(storage, clock).is_paused


# ── uploading ────────────────────────────────────────────────────────────────

@pytest.fixture
def lexicon():
    return FakeLexicon()


@pytest.fixture
def fake_transcriber():
    return FakeTranscriber()


@pytest.fixture
def uploader(storage, fake_transcriber, lexicon):
    return RecordingUploader(storage, fake_transcriber, lexicon)


def test_a_finished_recording_is_uploaded_in_order_and_leaves_nothing_behind(
        recorder, storage, clock, uploader, lexicon, fake_transcriber):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 45)
    recorder.add_spoken_text("I open the door.")
    recorder.end()
    recorder.wait_for_disk()
    uploader.upload_everything()
    assert [call[0] for call in lexicon.calls] == ["start", "segment", "segment", "segment", "end"]
    assert [text for _, _, text in lexicon.segments] == ["40 seconds of talk", "5 seconds of talk", "I open the door."]
    assert set(fake_transcriber.vocabularies) == {"Blackmoor, Strahd"}
    assert storage.folders() == []


def test_audio_is_deleted_during_the_recording_once_its_text_is_saved(recorder, storage, clock, uploader, lexicon):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 41)
    recorder.wait_for_disk()
    uploader.upload_everything()
    [folder] = storage.folders()
    assert folder.segment_files() == []
    assert len(lexicon.segments) == 1
    assert "end" not in [call[0] for call in lexicon.calls]


@pytest.mark.parametrize("broken_service", ["speech-to-text", "lexicon"])
def test_an_outage_keeps_the_audio_and_the_next_try_continues(
        recorder, storage, clock, uploader, lexicon, fake_transcriber, broken_service):
    if broken_service == "lexicon":
        lexicon.problem = LexiconUnavailable("down")
    else:
        fake_transcriber.problem = TranscriptionUnavailable("down")
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 85)
    recorder.end()
    recorder.wait_for_disk()
    with pytest.raises((LexiconUnavailable, TranscriptionUnavailable)):
        uploader.upload_everything()
    assert len(storage.folders()[0].segment_files()) == 3

    lexicon.problem = fake_transcriber.problem = None
    # A new uploader, as after a reboot
    RecordingUploader(storage, fake_transcriber, lexicon).upload_everything()
    assert [number for number, _, _ in lexicon.segments] == [0, 1, 2]
    assert lexicon.calls[-1] == ("end", 7)
    assert storage.folders() == []


def test_pause_and_resume_are_reported_once(recorder, storage, uploader, lexicon):
    recorder.start(DND_SESSION)
    recorder.pause()
    recorder.wait_for_disk()
    uploader.upload_everything()
    uploader.upload_everything()
    recorder.resume()
    recorder.wait_for_disk()
    uploader.upload_everything()
    assert [call[0] for call in lexicon.calls] == ["start", "pause", "resume"]


def test_a_recording_deleted_on_the_website_is_thrown_away(recorder, storage, clock, uploader, lexicon):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 41)
    recorder.wait_for_disk()
    lexicon.add_transcript_segment = lambda *arguments: (_ for _ in ()).throw(RecordingNotFound("gone"))
    uploader.upload_everything()
    assert storage.folders()[0].segment_files() == []  # still recording, so the folder itself stays for now

    listen(recorder, clock, SPEECH, 41)
    recorder.end()
    recorder.wait_for_disk()
    uploader.upload_everything()
    assert storage.folders() == []
    assert "end" not in [call[0] for call in lexicon.calls]


def test_audio_that_can_never_be_transcribed_does_not_block_the_rest(
        recorder, storage, clock, uploader, lexicon, fake_transcriber):
    recorder.start(DND_SESSION)
    listen(recorder, clock, SPEECH, 5)
    recorder.add_spoken_text("after the bad one")
    recorder.end()
    recorder.wait_for_disk()
    fake_transcriber.problem = AudioRejected("no")
    uploader.upload_everything()
    assert [text for _, _, text in lexicon.segments] == ["after the bad one"]
    assert storage.folders() == []


# ── talking to Lexicon and to the speech-to-text service ─────────────────────

def answer_with(monkeypatch, module, function_name, *answers):
    """Replace one httpx function; returns the list of requests it got."""
    requests = []
    remaining = list(answers)

    def respond(*arguments, **options):
        requests.append((arguments, options))
        answer = remaining.pop(0)
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        content = body if isinstance(body, str) else json.dumps(body)
        return httpx.Response(status, content=content, request=httpx.Request("POST", "http://lexicon.test"))

    monkeypatch.setattr(module.httpx, function_name, respond)
    return requests


def test_lexicon_is_tried_on_the_lan_first_then_through_the_tunnel(monkeypatch):
    requests = answer_with(monkeypatch, lexicon_client, "request",
                           httpx.ConnectError("off"), (200, {"success": True, "recordingId": 3}))
    client = LexiconRecordingClient(["http://lan:1/", "https://tunnel"], "secret")
    assert client.start_recording("DND_SESSION", "key", 1.5)["recordingId"] == 3
    assert [arguments[1] for arguments, _ in requests] == [
        "http://lan:1/api/recorder/recordings", "https://tunnel/api/recorder/recordings"]
    assert requests[0][1]["json"] == {"type": "DND_SESSION", "recorderKey": "key", "startedAtEpochMillis": 1500}
    assert requests[0][1]["headers"] == {"X-Lexi-Token": "secret"}


@pytest.mark.parametrize("status, body, expected", [
    (404, {"success": False, "message": "No such recording."}, RecordingNotFound),
    (409, {"success": False, "message": "It already ended."}, RequestRefused),
    (404, {"status": 404, "error": "Not Found"}, LexiconUnavailable),  # an older Lexicon without these routes
    (404, "<html>tunnel error</html>", LexiconUnavailable),
    (401, {"success": False, "message": "Sign in first."}, LexiconUnavailable),
    (503, {"success": False, "message": "Try later."}, LexiconUnavailable),
    (200, "<html>a login page</html>", LexiconUnavailable),
])
def test_only_a_real_refusal_from_lexicon_is_final(monkeypatch, status, body, expected):
    answer_with(monkeypatch, lexicon_client, "request", (status, body))
    with pytest.raises(expected) as raised:
        LexiconRecordingClient(["http://lan"], "secret").pause_recording(1)
    assert type(raised.value) is expected


def test_the_transcriber_asks_for_the_recording_model_and_passes_the_names(monkeypatch):
    requests = answer_with(monkeypatch, transcriber, "post", (200, {"transcript": " Hello. "}))
    assert RecordingTranscriber("http://stt/", "secret", SAMPLE_RATE).transcribe(b"pcm", "Strahd") == "Hello."
    assert requests[0][1]["params"] == {"sample_rate": SAMPLE_RATE, "profile": "recording", "vocabulary": "Strahd"}
    assert requests[0][1]["headers"]["Authorization"] == "Bearer secret"


@pytest.mark.parametrize("answer, expected", [
    (httpx.ReadTimeout("slow"), TranscriptionUnavailable),
    ((500, {}), TranscriptionUnavailable),
    ((401, {}), TranscriptionUnavailable),
    ((200, {"unexpected": 1}), TranscriptionUnavailable),
    ((400, {}), AudioRejected),
])
def test_transcriber_problems(monkeypatch, answer, expected):
    answer_with(monkeypatch, transcriber, "post", answer)
    with pytest.raises(expected):
        RecordingTranscriber("http://stt", "secret", SAMPLE_RATE).transcribe(b"pcm", "")


# ── summarizing ──────────────────────────────────────────────────────────────

GOOD_SUMMARY = "\n".join(f"## {section.heading}\nSomething." for section in DND_SESSION.summary_sections)


class FakeBrain:
    def __init__(self, *summaries, problem=None, event_types=()):
        self.summaries = list(summaries)
        self.problem = problem
        self.event_types = event_types
        self.prompts = []

    def stream_turn(self, message, *, chat_id=None, on_token=None, on_event=None):
        assert chat_id is None, "every request must be a new chat"
        if self.problem:
            raise self.problem
        self.prompts.append(message)
        for event_type in self.event_types:
            on_event({"type": event_type})
        is_final_request = "BEGIN NOTES" in message
        return SimpleNamespace(text=self.summaries.pop(0) if is_final_request else "short notes", chat_id="x")


def recording_awaiting_summary(segment_count=3, words_per_segment=10):
    return {"id": 7, "type": "DND_SESSION", "title": "D&D session", "vocabulary": "Blackmoor",
            "transcript": [{"sequenceNumber": number, "secondsFromStart": number * 30,
                            "text": " ".join([f"word{number}"] * words_per_segment)}
                           for number in range(segment_count)]}


def make_summarizer(lexicon, brain, words_per_part=3000):
    return RecordingSummarizer(lexicon, brain, words_per_part=words_per_part, check_interval_s=1)


def test_a_long_transcript_is_split_without_losing_a_word():
    texts = [f"a{number} b{number} c{number}" for number in range(10)] + ["long " * 25]
    parts = split_into_parts(texts, 10)
    assert all(len(part.split()) <= 10 for part in parts)
    assert " ".join(parts).split() == " ".join(texts).split()


def test_the_brain_reads_every_part_and_the_summary_is_saved(lexicon):
    lexicon.awaiting_summary = [recording_awaiting_summary(segment_count=6)]
    brain = FakeBrain(f"<think>Let me see.</think>\n{GOOD_SUMMARY}")
    assert make_summarizer(lexicon, brain, words_per_part=20).summarize_next() is True
    assert lexicon.summaries == {7: GOOD_SUMMARY}
    assert len(brain.prompts) == 4  # three parts of notes, one summary
    assert all(f"word{number}" in "".join(brain.prompts[:3]) for number in range(6))
    assert all("Blackmoor" in prompt for prompt in brain.prompts)


def test_nothing_waiting_means_nothing_to_do(lexicon):
    assert make_summarizer(lexicon, FakeBrain()).summarize_next() is False


def test_a_brain_that_is_off_leaves_the_recording_waiting(lexicon):
    lexicon.awaiting_summary = [recording_awaiting_summary()]
    with pytest.raises(BrainUnreachable):
        make_summarizer(lexicon, FakeBrain(problem=BrainUnreachable("off"))).summarize_next()
    assert len(lexicon.awaiting_summary) == 1
    assert lexicon.summary_errors == {}


def test_a_summary_without_all_headings_is_tried_once_more(lexicon):
    lexicon.awaiting_summary = [recording_awaiting_summary()]
    make_summarizer(lexicon, FakeBrain("## Story\nOnly this.", GOOD_SUMMARY)).summarize_next()
    assert lexicon.summaries == {7: GOOD_SUMMARY}


def test_a_summary_that_stays_incomplete_is_reported(lexicon):
    lexicon.awaiting_summary = [recording_awaiting_summary()]
    make_summarizer(lexicon, FakeBrain("## Story\nOnly this.", "## Story\nOnly this.")).summarize_next()
    assert lexicon.summaries == {}
    assert "Open threads" in lexicon.summary_errors[7]


def test_a_document_instead_of_an_answer_is_reported(lexicon):
    """Seen for real: Obrenna built a document and only answered 'Created the document "Structured Report"'."""
    lexicon.awaiting_summary = [recording_awaiting_summary()]
    make_summarizer(lexicon, FakeBrain(GOOD_SUMMARY, event_types=["agent.artifact_ready"])).summarize_next()
    assert lexicon.summaries == {}
    assert "document" in lexicon.summary_errors[7]


def test_a_summary_without_any_content_is_reported(lexicon):
    lexicon.awaiting_summary = [recording_awaiting_summary()]
    empty_summary = "\n\n".join(f"## {section.heading}\nNothing noted." for section in DND_SESSION.summary_sections)
    make_summarizer(lexicon, FakeBrain(empty_summary)).summarize_next()
    assert lexicon.summaries == {}
    assert "nothing" in lexicon.summary_errors[7]


def test_an_error_from_the_brain_is_reported(lexicon):
    lexicon.awaiting_summary = [recording_awaiting_summary()]
    make_summarizer(lexicon, FakeBrain(problem=RuntimeError("Brain error: no such model"))).summarize_next()
    assert lexicon.summary_errors == {7: "Brain error: no such model"}


# ── the voice commands ───────────────────────────────────────────────────────

class FakeMedia:
    enabled = True
    is_playing = True

    def __init__(self):
        self.events = []

    def pause(self):
        self.events.append("pause")

    def resume(self):
        self.events.append("resume")

    def stop(self):
        self.events.append("stop")


def make_pipeline(monkeypatch, recorder, brain=None, media=None, audio_shared=True):
    config = LexiConfig()
    config.engines.audio_shared = audio_shared
    said = []
    engines = SimpleNamespace(
        stt=SimpleNamespace(transcribe=lambda pcm, sample_rate: said[-1]), tts=None, vad=None, wake=None)
    pipeline = VoicePipeline(config, brain or FakeBrain(problem=BrainUnreachable("off")),
                             SimpleNamespace(account_id=lambda: "owner"), engines=engines, media=media,
                             recorder=recorder)
    monkeypatch.setattr(pipeline_module.audio, "record_until_silence", lambda sample_rate, vad: b"pcm")
    spoken = []
    monkeypatch.setattr(pipeline, "speak_sentence", spoken.append)

    def say(sentence):
        said.append(sentence)
        spoken.clear()
        pipeline.run_voice_turn()
        return list(spoken)

    return say


def test_a_whole_recording_by_voice(monkeypatch, recorder):
    say = make_pipeline(monkeypatch, recorder)
    assert say("end the session") == ["I'm not recording anything."]
    [announcement] = say("start the D&D session")
    assert "recording" in announcement and "hey jarvis, end the session" in announcement
    assert recorder.is_open
    assert say("start the session") == ["I'm already recording."]
    say("pause the session")
    assert recorder.is_paused
    say("start the session")  # an understandable way to ask for "resume"
    assert recorder.is_open and not recorder.is_paused
    say("end the session")
    assert not recorder.is_open


def test_table_talk_that_woke_lexi_is_kept_and_not_answered_when_the_brain_is_off(monkeypatch, recorder, storage):
    say = make_pipeline(monkeypatch, recorder)
    assert say("I search the chest") == ["Sorry, the brain is offline right now."]  # not recording: say so
    say("start the session")
    assert say("I search the chest") == []
    recorder.wait_for_disk()
    [segment] = storage.folders()[0].segment_files()
    assert segment.path.read_text(encoding="utf-8") == "I search the chest"


def test_recording_is_refused_politely_where_it_is_not_possible(monkeypatch, storage, clock):
    assert make_pipeline(monkeypatch, None)("start the session") == ["Sorry, I can't record on this device."]
    full = make_recorder(storage, clock, min_free_disk_gb=10 ** 9)
    assert "storage" in make_pipeline(monkeypatch, full)("start the session")[0]
    assert storage.folders() == []


@pytest.mark.parametrize("audio_shared, expected_events", [(True, ["pause", "resume"]), (False, ["pause", "stop"])])
def test_paused_music_never_mutes_the_announcement(monkeypatch, recorder, audio_shared, expected_events):
    media = FakeMedia()
    say = make_pipeline(monkeypatch, recorder, media=media, audio_shared=audio_shared)
    assert len(say("start the session")) == 1
    assert media.events == expected_events


@pytest.mark.parametrize("summary_project_id", ["", "project-without-memory"])
def test_summaries_only_ever_use_their_own_project(tmp_path, monkeypatch, summary_project_id):
    monkeypatch.setenv("LEXI_TOOL_TOKEN", "secret")
    monkeypatch.setattr(RecordingUploader, "start", lambda self: None)
    started = []
    monkeypatch.setattr(RecordingSummarizer, "start", lambda self: started.append(self))
    config = LexiConfig()
    config.recording.folder = str(tmp_path / "recordings")
    config.recording.summary_project_id = summary_project_id
    config.engines.stt_remote_url = "http://stt"
    config.brain.project_id = "voice-project-with-memory"
    assert build_recorder(config, FakeVoiceActivityDetector()) is not None
    assert [summarizer._brain._cfg.project_id for summarizer in started] == ([summary_project_id] if summary_project_id else [])
    assert not any(summarizer._brain._cfg.web_search for summarizer in started)


def test_recording_stays_off_without_a_speech_to_text_service(tmp_path, monkeypatch):
    monkeypatch.setenv("LEXI_TOOL_TOKEN", "secret")
    config = LexiConfig()
    config.recording.folder = str(tmp_path / "recordings")
    config.engines.stt_remote_url = ""
    assert build_recorder(config, FakeVoiceActivityDetector()) is None
    assert not (tmp_path / "recordings").exists()
