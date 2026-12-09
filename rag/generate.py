import re

from .chunk import split_sentences
from .embed import tokenize

MIN_SENTENCE_CHARS = 30
MAX_SENTENCES = 3


def _plain(text):
    # Markdown headings and emphasis are noise inside an answer sentence.
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    joined = re.sub(r"#{1,6}\s*", "", " ".join(lines))
    joined = re.sub(r"[*`_]{1,3}", "", joined)
    return re.sub(r"\s+", " ", joined).strip()


class ExtractiveGenerator:
    def answer(self, question, hits):
        asked = set(tokenize(question))
        scored = []
        for number, hit in enumerate(hits, 1):
            for sentence in split_sentences(_plain(hit["text"])):
                terms = set(tokenize(sentence))
                overlap = len(asked & terms)
                if overlap == 0 or len(sentence) < MIN_SENTENCE_CHARS:
                    continue
                # Length normalisation stops a long sentence winning on volume alone.
                scored.append((overlap / (len(terms) ** 0.5), sentence, number))
        if not scored:
            return "No passage in the corpus covers that question."

        scored.sort(reverse=True)
        picked, seen = [], set()
        for _, sentence, number in scored:
            fingerprint = sentence[:60].lower()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            picked.append(f"{sentence} [{number}]")
            if len(picked) == MAX_SENTENCES:
                break
        return " ".join(picked)
