"""False wakes on the Pi: TV and room chatter woke Lexi, which then told nobody
"the brain is offline". Covers the multi-frame wake gate and the clipped
"on the live stream" command."""
from lexi.config import LexiConfig
from lexi.engines.wake import WakeGate
from lexi.intents import match_media_intent


# ── wake gate ─────────────────────────────────────────────────────────────────

def test_a_one_frame_spike_does_not_wake():
    gate = WakeGate(threshold=0.5, frames=2)
    assert [gate.update(s) for s in (0.1, 0.93, 0.2, 0.1)] == [False] * 4


def test_two_frames_in_a_row_wake_and_record_the_peak():
    gate = WakeGate(threshold=0.5, frames=2)
    assert [gate.update(s) for s in (0.2, 0.61, 0.88)] == [False, False, True]
    assert gate.last_peak == 0.88 and gate.last_frames == 2


def test_a_broken_run_starts_counting_again():
    gate = WakeGate(threshold=0.5, frames=3)
    results = [gate.update(s) for s in (0.7, 0.7, 0.3, 0.7, 0.7, 0.7)]
    assert results == [False, False, False, False, False, True]


def test_one_frame_keeps_the_old_behaviour():
    gate = WakeGate(threshold=0.5, frames=1)
    assert gate.update(0.5) is True


def test_reset_drops_a_run_in_progress():
    gate = WakeGate(threshold=0.5, frames=2)
    gate.update(0.9)
    gate.reset()
    assert gate.update(0.9) is False


def test_the_default_needs_two_frames():
    assert LexiConfig().engines.wake_frames == 2


# ── a clipped live-stream command ────────────────────────────────────────────

def test_a_live_stream_command_missing_its_first_word_still_joins():
    for phrase in (
        "on the live stream.",      # heard twice on the Pi for "join the live stream"
        "in the live stream",
        "to the live stream",
        "the live stream",
        "live stream",
        "Livestream.",
    ):
        assert match_media_intent(phrase) == {"action": "livestream"}, phrase


def test_other_phrases_with_live_stream_in_them_are_not_commands():
    assert match_media_intent("what is on the live stream") is None
    assert match_media_intent("the live stream was great last night") is None
