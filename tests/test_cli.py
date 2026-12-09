import pytest

import cli

DOC = "# Detection tuning\n\nTuning a rule means narrowing the query until it stops firing on noise.\n"


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text(DOC)
    return folder


def test_ingest_prints_counts_and_writes_the_index(docs, tmp_path, capsys):
    code = cli.main(["ingest", "--docs", str(docs), "--index", str(tmp_path / "idx")])

    out = capsys.readouterr().out
    assert code == 0
    assert "documents: 1" in out
    assert "chunks:" in out and "vocab:" in out
    assert (tmp_path / "idx" / "vectors.npz").exists()


def test_ask_prints_the_answer_and_the_sources(docs, tmp_path, capsys):
    index = str(tmp_path / "idx")
    cli.main(["ingest", "--docs", str(docs), "--index", index])
    capsys.readouterr()

    code = cli.main(["ask", "what does tuning a rule mean", "--index", index])

    out = capsys.readouterr().out
    assert code == 0
    assert "Tuning a rule" in out
    assert "retrieved:" in out
    assert "[1] a.md" in out


def test_ingest_on_an_empty_folder_exits_with_an_error(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no readable documents"):
        cli.main(["ingest", "--docs", str(empty), "--index", str(tmp_path / "idx")])


def test_ask_without_an_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli.main(["ask", "anything", "--index", str(tmp_path / "missing")])


def test_runs_as_a_script(docs, tmp_path):
    # Proves the __main__ entry point works, which importing the module cannot.
    import subprocess
    import sys

    index = str(tmp_path / "idx")
    ingest = subprocess.run(
        [sys.executable, "cli.py", "ingest", "--docs", str(docs), "--index", index],
        capture_output=True, text=True, cwd=".",
    )
    ask = subprocess.run(
        [sys.executable, "cli.py", "ask", "tuning a rule", "--index", index],
        capture_output=True, text=True, cwd=".",
    )

    assert ingest.returncode == 0 and "documents: 1" in ingest.stdout
    assert ask.returncode == 0 and "Tuning a rule" in ask.stdout
