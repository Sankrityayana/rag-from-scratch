import re

# Paragraphs first: they are the author's own topic boundaries.
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text):
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def _hard_split(text, max_chars):
    # No punctuation to split on, so the budget becomes the boundary.
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _units(paragraph, max_chars):
    if len(paragraph) <= max_chars:
        return [paragraph]
    units, buffer = [], ""
    for sentence in split_sentences(paragraph):
        if len(sentence) > max_chars:
            if buffer:
                units.append(buffer)
                buffer = ""
            units.extend(_hard_split(sentence, max_chars))
            continue
        if buffer and len(buffer) + len(sentence) + 1 > max_chars:
            units.append(buffer)
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip()
    if buffer:
        units.append(buffer)
    return units


def _tail(text, overlap_chars):
    # Whole sentences only: a chunk starting mid-sentence reads and embeds worse.
    out = ""
    for sentence in reversed(split_sentences(text)):
        # A heading carried into the next chunk arrives glued to a sentence.
        if sentence.lstrip().startswith("#"):
            continue
        if len(out) + len(sentence) + 1 > overlap_chars:
            break
        out = f"{sentence} {out}".strip()
    return out


def _iter_paragraphs(text):
    # finditer instead of split: a 20 MB document never holds every paragraph at once.
    start = 0
    for match in _PARAGRAPH.finditer(text):
        paragraph = text[start : match.start()].strip()
        if paragraph:
            yield paragraph
        start = match.end()
    tail = text[start:].strip()
    if tail:
        yield tail


def _iter_units(paragraphs, max_chars):
    for paragraph in paragraphs:
        yield from _units(paragraph, max_chars)


def chunk_text(text, max_chars=700, overlap_chars=150, max_chunks=500):
    chunks, current = [], ""
    for unit in _iter_units(_iter_paragraphs(text), max_chars):
        if current and len(current) + len(unit) + 2 > max_chars:
            chunks.append(current)
            # The tail must fit beside the unit, or the overlap itself overflows.
            room = max(0, min(overlap_chars, max_chars - len(unit) - 2))
            tail = _tail(current, room)
            current = f"{tail}\n\n{unit}" if tail else unit
        else:
            current = f"{current}\n\n{unit}" if current else unit
        if len(chunks) >= max_chunks:
            # One huge document must not own the whole index.
            return chunks
    if current:
        chunks.append(current)
    return chunks[:max_chunks]
