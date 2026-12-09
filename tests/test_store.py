import numpy as np
import pytest

from rag.store import Index

CHUNKS = [
    {"source": "a.md", "chunk": 0, "text": "Cosine similarity measures the angle between two vectors."},
    {"source": "b.md", "chunk": 0, "text": "Preparation is the first incident response phase."},
    {"source": "c.md", "chunk": 0, "text": "Summarize groups rows in KQL by a column."},
]


def test_search_ranks_the_matching_chunk_first():
    hits = Index().build(CHUNKS).search("which kql operator groups rows", k=3)
    assert hits[0]["source"] == "c.md"
    assert hits[0]["score"] > 0


def test_scores_are_sorted_descending():
    hits = Index().build(CHUNKS).search("vectors angle similarity", k=3)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_chunks_with_no_shared_terms_are_dropped():
    hits = Index().build(CHUNKS).search("cosine similarity", k=3)
    assert [h["source"] for h in hits] == ["a.md"]


def test_k_larger_than_the_index_is_safe():
    hits = Index().build(CHUNKS).search("kql summarize rows", k=99)
    assert 0 < len(hits) <= len(CHUNKS)


def test_empty_index_returns_no_hits():
    assert Index().search("anything", k=3) == []


def test_search_returns_chunk_metadata():
    hit = Index().build(CHUNKS).search("cosine", k=1)[0]
    assert hit["source"] == "a.md" and hit["chunk"] == 0 and "text" in hit


def test_save_then_load_gives_identical_results(tmp_path):
    index = Index().build(CHUNKS)
    index.save(tmp_path / "idx")
    loaded = Index.load(tmp_path / "idx")

    query = "which kql operator groups rows"
    assert loaded.search(query, k=3) == index.search(query, k=3)


def test_loaded_index_keeps_the_vocabulary(tmp_path):
    index = Index().build(CHUNKS)
    index.save(tmp_path / "idx")
    loaded = Index.load(tmp_path / "idx")

    assert loaded.vectorizer.vocab == index.vectorizer.vocab
    assert np.allclose(loaded.vectorizer.idf, index.vectorizer.idf)


def test_loading_a_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Index.load(tmp_path / "nope")
