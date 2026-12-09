import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import run_eval
from rag.pipeline import RAG

DOC = (
    "# Detection tuning\n\n"
    "Tuning a rule means narrowing the query until it stops firing on noise.\n\n"
    "Containment stops the spread of an intrusion quickly.\n"
)


@pytest.fixture
def setup(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(DOC)
    index = tmp_path / "idx"
    RAG.ingest(docs, index)

    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            [
                {
                    "question": "what stops the spread of an intrusion",
                    "source": "a.md",
                    "terms": ["spread"],
                    "expect": "hit",
                },
                {
                    "question": "how long does azure retain audit records",
                    "source": None,
                    "terms": [],
                    "expect": "refuse",
                },
            ]
        )
    )
    return index, questions


def test_exits_zero_when_every_question_behaves(setup):
    index, questions = setup
    assert run_eval.main(["--index", str(index), "--questions", str(questions)]) == 0


def test_exits_one_when_an_expected_hit_is_missing(setup, tmp_path):
    index, _ = setup
    wrong = tmp_path / "wrong.json"
    wrong.write_text(
        json.dumps(
            [{"question": "what is the capital of france", "source": "a.md", "terms": ["paris"], "expect": "hit"}]
        )
    )
    assert run_eval.main(["--index", str(index), "--questions", str(wrong)]) == 1


def test_a_predicted_miss_that_is_refused_counts_as_correct(setup, tmp_path):
    index, _ = setup
    miss = tmp_path / "miss.json"
    miss.write_text(
        json.dumps(
            [
                {
                    "question": "what is the capital of france",
                    "source": "a.md",
                    "terms": ["paris"],
                    "expect": "miss",
                }
            ]
        )
    )
    assert run_eval.main(["--index", str(index), "--questions", str(miss)]) == 0


def test_a_miss_from_another_source_counts_as_correct(setup, tmp_path):
    # Answered, but from a document other than the one the question expected.
    index, _ = setup
    miss = tmp_path / "other.json"
    miss.write_text(
        json.dumps(
            [
                {
                    "question": "what stops the spread of an intrusion",
                    "source": "other.md",
                    "terms": ["spread"],
                    "expect": "miss",
                }
            ]
        )
    )
    assert run_eval.main(["--index", str(index), "--questions", str(miss)]) == 0


def test_sweep_compares_chunk_sizes(setup, tmp_path):
    _, questions = setup
    docs = tmp_path / "docs"
    assert run_eval.main(["--sweep", "--docs", str(docs), "--questions", str(questions)]) == 0
