import numpy as np
import pytest

from rag.embed import STOPWORDS, TfidfVectorizer, tokenize


def test_tokenize_drops_stopwords_and_single_characters():
    assert tokenize("The quick a brown fox is a runner") == ["quick", "brown", "fox", "runner"]


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("KQL, operators: summarize/sort!") == ["kql", "operators", "summarize", "sort"]


def test_vocabulary_is_sorted_and_mapped_to_columns():
    vec = TfidfVectorizer().fit(["gamma alpha", "beta alpha"])
    assert list(vec.vocab) == ["alpha", "beta", "gamma"]
    assert vec.vocab["alpha"] == 0


def test_rare_term_gets_a_higher_idf_than_a_common_one():
    vec = TfidfVectorizer().fit(["common common common", "common rare"])
    assert vec.idf[vec.vocab["rare"]] > vec.idf[vec.vocab["common"]]


def test_term_in_every_document_gets_the_lowest_idf():
    vec = TfidfVectorizer().fit(["alpha beta", "alpha gamma", "alpha delta"])
    assert vec.idf[vec.vocab["alpha"]] == pytest.approx(1.0)


def test_rows_are_unit_length():
    matrix = TfidfVectorizer().fit_transform(["alpha beta", "beta gamma", "gamma delta"])
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_sublinear_tf_keeps_repeats_from_dominating():
    vec = TfidfVectorizer().fit(["word word word word other", "other thing"])
    once = vec.transform(["word other"])[0]
    many = vec.transform(["word word word word other"])[0]
    assert many[vec.vocab["word"]] < 4 * once[vec.vocab["word"]]


def test_unseen_query_terms_are_ignored():
    vec = TfidfVectorizer().fit(["alpha beta"])
    vector = vec.transform(["alpha zzzz"])[0]
    assert vector[vec.vocab["alpha"]] > 0
    assert vector.shape[0] == 2


def test_query_with_no_known_terms_gives_a_zero_vector():
    vec = TfidfVectorizer().fit(["alpha beta"])
    assert not vec.transform(["zzzz qqqq"])[0].any()


def test_fit_transform_matches_fit_then_transform():
    docs = ["alpha beta", "beta gamma"]
    vec = TfidfVectorizer()
    assert np.array_equal(vec.fit_transform(docs), TfidfVectorizer().fit(docs).transform(docs))


def test_stopword_list_is_not_empty():
    assert "the" in STOPWORDS and "which" in STOPWORDS


def test_kql_operators_survive_the_stopword_list():
    # "where" and "by" are KQL operators, so they must reach the index.
    assert tokenize("where by has not on in") == ["where", "by", "has", "not", "on", "in"]
    assert "the" not in tokenize("the where clause")
    assert "and" not in tokenize("and rows")
