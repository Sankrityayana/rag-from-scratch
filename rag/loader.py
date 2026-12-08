import unicodedata
from pathlib import Path

# Caps stop one oversized or binary file from reaching the index.
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_SNIFF_BYTES = 8192

# Allowlist: anything unlisted, including extensionless files like .env, is rejected.
TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}

# Invisible to a reader, meaningful to a tokenizer: controls, BOM, zero-width, bidi.
STRIP = {
    cp: None
    for cp in (
        *range(0x00, 0x09),
        *range(0x0B, 0x20),
        *range(0x7F, 0xA0),
        0x00AD,
        0x061C,
        0x180E,
        *range(0x200B, 0x2010),
        *range(0x202A, 0x202F),
        *range(0x2060, 0x2065),
        *range(0x2066, 0x206A),
        0xFEFF,
    )
}


def _clean(text):
    # NFC first so the same filename or word never splits into two spellings.
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").translate(STRIP))


def _candidates(root):
    if root.is_file():
        return [root]
    # Sorted so chunk ids stay stable between runs; hidden dirs hold .git and the index.
    return [
        path
        for path in sorted(root.rglob("*"))
        if not any(part.startswith(".") for part in path.relative_to(root).parts) and path.is_file()
    ]


def load_documents(path):
    root = Path(path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"no such path: {root}")

    documents = []
    for file in _candidates(root):
        if file.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            # Resolve: a link inside the folder can still point at ~/.ssh.
            resolved = file.resolve()
            if root.is_dir() and not resolved.is_relative_to(root):
                continue
            if resolved.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = resolved.read_bytes()
        except OSError:
            # One unreadable or vanishing file must not end the ingest.
            continue
        if b"\x00" in raw[:MAX_SNIFF_BYTES]:
            continue
        text = _clean(raw.decode("utf-8", "replace"))
        if not text.strip():
            continue
        # Relative source keeps citations short and the index portable across machines.
        source = resolved.relative_to(root).as_posix() if root.is_dir() else resolved.name
        documents.append({"source": source, "text": text})
    return documents
