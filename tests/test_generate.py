from rag.generate import ExtractiveGenerator

HITS = [
    {
        "source": "kql.md",
        "chunk": 0,
        "text": "## Operators\n\nsummarize aggregates rows into groups by a column. "
        "where filters rows before aggregation happens.",
        "score": 0.4,
    },
    {
        "source": "ir.md",
        "chunk": 3,
        "text": "Containment stops the spread of an intrusion quickly. "
        "Eradication removes the foothold the attacker left behind.",
        "score": 0.2,
    },
]


def test_picks_the_sentence_matching_the_question():
    answer = ExtractiveGenerator().answer("which operator aggregates rows", HITS)
    assert "summarize aggregates rows" in answer
    assert "[1]" in answer


def test_citation_points_at_the_chunk_it_came_from():
    answer = ExtractiveGenerator().answer("what removes the foothold", HITS)
    assert "Eradication removes the foothold" in answer
    assert "[2]" in answer


def test_says_so_when_nothing_matches():
    answer = ExtractiveGenerator().answer("what is the capital of france", HITS)
    assert answer == "No passage in the corpus covers that question."


def test_never_returns_more_than_three_sentences():
    hits = [
        {
            "source": "many.md",
            "chunk": 0,
            "text": " ".join(f"Detection rule number {i} covers tuning in detail." for i in range(10)),
            "score": 0.5,
        }
    ]
    answer = ExtractiveGenerator().answer("detection rule tuning", hits)
    assert answer.count("[1]") <= 3


def test_headings_never_reach_the_answer():
    answer = ExtractiveGenerator().answer("which operator aggregates rows", HITS)
    assert "##" not in answer
    assert "Operators" not in answer


def test_inline_heading_markers_are_stripped():
    # A heading carried by the chunk overlap arrives mid-line, not at line start.
    hits = [
        {
            "source": "kql.md",
            "chunk": 4,
            "text": "Scheduling rules handle everything else. ## Tuning A detection that "
            "fires a hundred times a day is noise.",
            "score": 0.4,
        }
    ]
    answer = ExtractiveGenerator().answer("tuning detection noise", hits)
    assert "##" not in answer


def test_short_fragments_are_ignored():
    hits = [{"source": "x.md", "chunk": 0, "text": "kql.", "score": 0.9}]
    assert ExtractiveGenerator().answer("kql", hits) == "No passage in the corpus covers that question."


def test_repeated_sentences_are_not_repeated_in_the_answer():
    hits = [
        {"source": "a.md", "chunk": 0, "text": "Tuning reduces alert noise from noisy rules.", "score": 0.4},
        {"source": "b.md", "chunk": 0, "text": "Tuning reduces alert noise from noisy rules.", "score": 0.3},
    ]
    answer = ExtractiveGenerator().answer("tuning alert noise", hits)
    assert answer.count("Tuning reduces alert noise") == 1
