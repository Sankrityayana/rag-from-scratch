import json
from pathlib import Path

import numpy as np

from .embed import TfidfVectorizer


class Index:
    def __init__(self, vectorizer=None, matrix=None, chunks=None):
        self.vectorizer = vectorizer if vectorizer is not None else TfidfVectorizer()
        self.matrix = matrix if matrix is not None else np.zeros((0, 0))
        self.chunks = chunks if chunks is not None else []

    def build(self, chunks):
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])
        return self

    def search(self, query, k=4):
        if not self.chunks:
            return []
        # Rows are unit length, so the dot product is already the cosine.
        scores = self.matrix @ self.vectorizer.transform([query])[0]
        order = np.argsort(-scores)[:k]
        return [
            {**self.chunks[i], "score": round(float(scores[i]), 4)}
            for i in order
            if scores[i] > 0
        ]

    def save(self, path):
        # An empty index loads fine and answers nothing, so it must not reach disk.
        if not self.chunks:
            raise ValueError("refusing to write an index with zero chunks")
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / "vectors.npz", matrix=self.matrix)
        (target / "chunks.json").write_text(json.dumps(self.chunks, indent=1))
        # The vocabulary has to travel with the vectors: a query vectorised against a
        # different vocabulary scores confidently and means nothing.
        (target / "vectorizer.json").write_text(
            json.dumps({"vocab": self.vectorizer.vocab, "idf": self.vectorizer.idf.tolist()})
        )

    @classmethod
    def load(cls, path):
        target = Path(path)
        if not (target / "vectors.npz").exists():
            raise FileNotFoundError(f"no index at {target}")

        saved = json.loads((target / "vectorizer.json").read_text())
        vectorizer = TfidfVectorizer()
        vectorizer.vocab = {term: int(col) for term, col in saved["vocab"].items()}
        vectorizer.idf = np.array(saved["idf"])
        return cls(
            vectorizer,
            np.load(target / "vectors.npz")["matrix"],
            json.loads((target / "chunks.json").read_text()),
        )
