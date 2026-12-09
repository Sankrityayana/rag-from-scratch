import pytest

from rag.pipeline import RAG
from rag.store import Index

DOC_A = "# Detection tuning\n\nTuning a rule means narrowing the query until it stops firing on noise.\n\n" \
        "Track true positives per rule rather than per tenant.\n"
DOC_B = "# Incident response\n\nContainment stops the spread of an intrusion.\n\n" \
        "Eradication removes the foothold the attacker left behind.\n"


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text(DOC_A)
    (folder / "b.md").write_text(DOC_B)
    return folder


def test_ingest_writes_an_index_and_returns_a_rag(docs, tmp_path):
    rag = RAG.ingest(docs, tmp_path / "idx")
    assert len(rag.index.chunks) > 0
    assert (tmp_path / "idx" / "vectors.npz").exists()


def test_ask_returns_an_answer_and_ranked_sources(docs, tmp_path):
    result = RAG.ingest(docs, tmp_path / "idx").ask("what stops the spread of an intrusion")

    assert "Containment" in result["answer"]
    assert result["sources"][0]["source"] == "b.md"
    assert result["sources"][0]["n"] == 1
    assert 0 < result["sources"][0]["score"] <= 1.0


def test_sources_are_numbered_in_score_order(docs, tmp_path):
    result = RAG.ingest(docs, tmp_path / "idx").ask("detection tuning noise", k=3)
    numbers = [source["n"] for source in result["sources"]]
    scores = [source["score"] for source in result["sources"]]
    assert numbers == list(range(1, len(numbers) + 1))
    assert scores == sorted(scores, reverse=True)


def test_ingest_refuses_an_empty_corpus(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no readable documents"):
        RAG.ingest(empty, tmp_path / "idx")


def test_saving_an_index_with_no_chunks_is_refused(tmp_path):
    with pytest.raises(ValueError, match="zero chunks"):
        Index().save(tmp_path / "idx")


def test_index_survives_a_round_trip_to_disk(docs, tmp_path):
    RAG.ingest(docs, tmp_path / "idx")
    question = "what removes the foothold"
    fresh = RAG.load(tmp_path / "idx")
    assert fresh.ask(question)["sources"][0]["source"] == "b.md"


def test_unknown_question_returns_the_no_passage_message(docs, tmp_path):
    result = RAG.ingest(docs, tmp_path / "idx").ask("what is the capital of france")
    assert result["answer"] == "No passage in the corpus covers that question."
    assert result["sources"] == []


def test_refuses_a_question_the_corpus_does_not_cover(docs, tmp_path):
    rag = RAG.ingest(docs, tmp_path / "idx")
    result = rag.ask("how long does azure retain audit records")

    assert result["answer"] == "No passage in the corpus covers that question."
    assert result["sources"] == []


def test_coverage_is_zero_for_a_question_with_no_known_terms(docs, tmp_path):
    rag = RAG.ingest(docs, tmp_path / "idx")
    hits = rag.index.search("detection tuning noise", 4)

    assert rag.coverage("zzzz qqqq", hits) == 0.0


def test_coverage_is_zero_when_nothing_was_retrieved(docs, tmp_path):
    rag = RAG.ingest(docs, tmp_path / "idx")
    assert rag.coverage("detection tuning", []) == 0.0


def test_coverage_is_high_for_a_question_the_corpus_covers(docs, tmp_path):
    rag = RAG.ingest(docs, tmp_path / "idx")
    hits = rag.index.search("what stops the spread of an intrusion", 4)

    assert rag.coverage("what stops the spread of an intrusion", hits) > 0.45
