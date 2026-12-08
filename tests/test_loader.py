import pytest

import rag.loader as loader
from rag.loader import load_documents


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


def test_loads_text_files_with_relative_sources(docs):
    (docs / "a.md").write_text("alpha detection\n")
    (docs / "sub").mkdir()
    (docs / "sub" / "b.txt").write_text("beta tuning\n")

    result = load_documents(docs)

    assert [d["source"] for d in result] == ["a.md", "sub/b.txt"]
    assert result[0]["text"] == "alpha detection\n"
    assert not any(d["source"].startswith("/") for d in result)


def test_single_file_root_uses_its_name(tmp_path):
    one = tmp_path / "solo.md"
    one.write_text("solo\n")
    assert load_documents(one)[0]["source"] == "solo.md"


def test_hidden_files_and_directories_are_ignored(docs):
    (docs / "visible.md").write_text("yes\n")
    (docs / ".hidden.md").write_text("no\n")
    (docs / ".git").mkdir()
    (docs / ".git" / "config.md").write_text("no\n")
    (docs / ".index").mkdir()
    (docs / ".index" / "chunks.json").write_text("{}")

    assert [d["source"] for d in load_documents(docs)] == ["visible.md"]


@pytest.mark.parametrize(
    "name, content",
    [
        ("data.json", b"{}"),
        ("image.png", b"\x89PNG\r\n"),
        ("bin.txt", b"text\x00\x00binary\x00"),
        ("zero.txt", b""),
        ("blank.md", b"   \n\n\t\n"),
    ],
)
def test_unusable_files_are_skipped(docs, name, content):
    (docs / "keep.md").write_text("yes\n")
    (docs / name).write_bytes(content)

    assert [d["source"] for d in load_documents(docs)] == ["keep.md"]


def test_oversized_file_is_skipped(docs, monkeypatch):
    # Shrink the cap rather than write a 20 MB file.
    monkeypatch.setattr(loader, "MAX_FILE_BYTES", 100)
    (docs / "keep.md").write_text("yes\n")
    (docs / "big.md").write_text("x" * 200)

    assert [d["source"] for d in load_documents(docs)] == ["keep.md"]


def test_symlink_outside_root_is_skipped(docs, tmp_path):
    secret = tmp_path / "secret.md"
    secret.write_text("do not index\n")
    (docs / "keep.md").write_text("yes\n")
    (docs / "leak.md").symlink_to(secret)

    assert [d["source"] for d in load_documents(docs)] == ["keep.md"]


def test_directory_symlink_is_not_followed(docs, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("no\n")
    (docs / "keep.md").write_text("yes\n")
    (docs / "escape").symlink_to(outside)

    assert [d["source"] for d in load_documents(docs)] == ["keep.md"]


def test_broken_symlink_does_not_stop_the_load(docs):
    (docs / "keep.md").write_text("yes\n")
    (docs / "gone.md").symlink_to(docs / "nowhere.md")

    assert [d["source"] for d in load_documents(docs)] == ["keep.md"]


def test_unreadable_file_does_not_stop_the_load(docs):
    (docs / "keep.md").write_text("yes\n")
    locked = docs / "locked.md"
    locked.write_text("no\n")
    # chmod 0 denies read to the owner, which is the only way to test this as uid 1000.
    locked.chmod(0o000)
    try:
        assert [d["source"] for d in load_documents(docs)] == ["keep.md"]
    finally:
        locked.chmod(0o600)


def test_bom_and_control_characters_are_stripped(docs):
    (docs / "bom.md").write_bytes(b"\xef\xbb\xbfBOM start")
    (docs / "esc.md").write_bytes(b"esc \x1b[31mred\x1b[0m zero \xe2\x80\x8bwidth")

    result = {d["source"]: d["text"] for d in load_documents(docs)}

    assert result["bom.md"] == "BOM start"
    assert "\x1b" not in result["esc.md"]
    assert "\u200b" not in result["esc.md"]
    assert "[31mred" in result["esc.md"]


def test_crlf_becomes_lf(docs):
    (docs / "win.md").write_bytes(b"line one\r\nline two\r\n")
    assert load_documents(docs)[0]["text"] == "line one\nline two\n"


def test_output_is_deterministic(docs):
    for name in ("c.md", "a.md", "b.md"):
        (docs / name).write_text(f"{name}\n")
    assert load_documents(docs) == load_documents(docs)


def test_missing_path_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_empty_folder_returns_empty_list(docs):
    assert load_documents(docs) == []


def test_unicode_is_normalised_to_nfc(docs):
    # macOS writes filenames and text decomposed; NFC keeps one spelling of a word.
    decomposed = "cafe\u0301"
    (docs / "nfc.md").write_bytes(decomposed.encode())
    assert load_documents(docs)[0]["text"] == "caf\u00e9"
