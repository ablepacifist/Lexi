import pytest

from lexi.audio import SentenceChunker


def test_emits_on_sentence_boundary():
    c = SentenceChunker()
    assert c.feed("Hello") == []
    assert c.feed(" world.") == []  # boundary needs trailing whitespace/newline
    out = c.feed(" Next one!")
    assert out == ["Hello world."]
    assert c.flush() == "Next one!"


def test_multiple_sentences_in_one_feed():
    c = SentenceChunker()
    out = c.feed("One. Two? Three! ")
    assert out == ["One.", "Two?", "Three!"]
    assert c.flush() is None


def test_newline_is_a_boundary():
    c = SentenceChunker()
    out = c.feed("a line\nmore")
    assert out == ["a line"]
    assert c.flush() == "more"


def test_soft_flush_when_no_punctuation():
    c = SentenceChunker(soft_flush_chars=20)
    long_no_punct = "word " * 10  # 50 chars, no terminal punctuation
    out = c.feed(long_no_punct)
    assert out, "should soft-flush a long run with no sentence boundary"
    assert all(s.strip() for s in out)


def test_flush_returns_remainder_without_punctuation():
    c = SentenceChunker()
    c.feed("dangling text")
    assert c.flush() == "dangling text"
    assert c.flush() is None


def _spoken(answer: str) -> list[str]:
    chunker = SentenceChunker()
    spoken = [sentence for character in answer for sentence in chunker.feed(character)]
    rest = chunker.flush()
    return spoken + ([rest] if rest else [])


@pytest.mark.parametrize("heading", ["Sources:", "**Sources:**", "## Sources", "Source:", "sources"])
def test_a_list_of_sources_is_not_spoken(heading):
    answer = f"It is cold.\n\n{heading}\n- [The Weather](https://w.example/a)\n- https://b.example/c"
    assert _spoken(answer) == ["It is cold."]


def test_sources_on_one_line_are_not_spoken():
    assert _spoken("It is cold.\nSources: https://w.example/a") == ["It is cold."]


def test_the_word_sources_inside_an_answer_is_spoken():
    answer = "Sources of iron include beans.\nSources: say historians, are rare."
    assert _spoken(answer) == ["Sources of iron include beans.", "Sources: say historians, are rare."]


def test_the_next_answer_is_spoken_after_one_with_sources():
    chunker = SentenceChunker()
    chunker.feed("Cold.\nSources:\n- https://w.example")
    chunker.flush()
    assert chunker.feed("Warm. ") == ["Warm."]
