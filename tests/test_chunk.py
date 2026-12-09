import pytest

from rag.chunk import chunk_text, split_sentences


def test_short_text_is_one_chunk():
    assert chunk_text("One short paragraph.") == ["One short paragraph."]


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t\n"])
def test_empty_input_returns_no_chunks(text):
    assert chunk_text(text) == []


def test_no_chunk_exceeds_the_budget():
    text = "\n\n".join(f"Paragraph {i} covers detection tuning in some depth. " * 4 for i in range(30))
    chunks = chunk_text(text, max_chars=300, overlap_chars=80)

    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_adjacent_chunks_overlap():
    text = "\n\n".join(f"Sentence {i} says something about retrieval quality. " * 6 for i in range(20))
    chunks = chunk_text(text, max_chars=300, overlap_chars=100)

    shared = [
        any(s in chunks[i + 1] for s in split_sentences(chunks[i])[-2:])
        for i in range(len(chunks) - 1)
    ]
    assert any(shared)


def test_text_without_sentences_is_hard_split():
    chunks = chunk_text("x" * 40_000, max_chars=700)

    assert all(len(c) <= 700 for c in chunks)
    assert len(chunks) == 58


def test_giant_sentence_is_hard_split():
    chunks = chunk_text("y" * 2_000 + ".", max_chars=700)

    assert all(len(c) <= 700 for c in chunks)


def test_giant_sentence_flushes_the_buffer_first():
    # Short sentences buffered, then one sentence too long for any chunk.
    text = "Short lead in. " * 8 + "z" * 2_000 + "."
    chunks = chunk_text(text, max_chars=700)

    assert len(chunks) > 1
    assert all(len(c) <= 700 for c in chunks)
    assert chunks[0].startswith("Short lead in.")


def test_overlap_is_dropped_when_no_sentence_fits():
    # Every sentence is longer than the overlap budget, so nothing can be carried.
    text = "\n\n".join("A sentence long enough to overflow the overlap budget." for _ in range(12))
    chunks = chunk_text(text, max_chars=300, overlap_chars=10)

    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert all(c.startswith("A sentence") for c in chunks)


def test_overlap_can_carry_a_whole_small_chunk():
    # A generous overlap must still respect the chunk budget.
    text = "\n\n".join(f"Short sentence {i} about tuning." for i in range(40))
    chunks = chunk_text(text, max_chars=300, overlap_chars=300)

    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_overlap_carries_every_sentence_when_they_all_fit():
    # Two units joined by a blank line are 43 chars, but their sentences join to 42,
    # which is exactly the overlap room, so the tail loop runs to the end.
    first = "user user."
    second = "user log user sign event event."
    trigger = "a" * 75 + "."
    chunks = chunk_text("\n\n".join([first, second, trigger]), max_chars=120, overlap_chars=100)

    assert chunks[1].startswith(first)
    assert all(len(c) <= 120 for c in chunks)


def test_paragraphs_that_fit_are_kept_together():
    assert chunk_text("first para.\n\nsecond para.") == ["first para.\n\nsecond para."]


def test_max_chunks_caps_a_huge_document():
    text = "\n\n".join(f"Paragraph {i} with enough words to need its own chunk. " * 12 for i in range(400))
    chunks = chunk_text(text, max_chars=200, max_chunks=10)

    assert len(chunks) == 10


def test_a_heading_is_never_carried_into_the_next_chunk():
    # Without the guard the overlap glues "## Tuning" onto the previous sentence.
    text = "\n\n".join(["A" * 600 + ".", "## Tuning", "B" * 600 + "."])
    chunks = chunk_text(text, max_chars=700, overlap_chars=150)

    assert sum(chunk.count("## Tuning") for chunk in chunks) == 1


def test_large_document_does_not_build_every_paragraph():
    # Building the paragraph and unit lists first peaked at 5.5 MB on this input.
    import tracemalloc

    text = "\n\n".join(
        f"Paragraph {i} covers detection tuning in some depth and detail. " * 20 for i in range(2000)
    )
    tracemalloc.start()
    chunks = chunk_text(text, max_chars=700, max_chunks=500)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(chunks) == 500
    assert peak < 2_000_000


def test_output_is_deterministic():
    text = "\n\n".join(f"Paragraph {i} about tuning. " * 5 for i in range(20))
    assert chunk_text(text, max_chars=250) == chunk_text(text, max_chars=250)


def test_markdown_document_with_headings_and_paragraphs():
    # Self-contained: the repo ships no corpus, so tests must not read one from disk.
    text = "\n\n".join(
        ["# Detection tuning"]
        + [f"## Section {i}\n\nParagraph {i} explains tuning at length. " * 3 for i in range(12)]
    )
    chunks = chunk_text(text)

    assert len(chunks) > 1
    assert all(len(c) <= 700 for c in chunks)
    assert all(c.strip() for c in chunks)
