from .chunk import chunk_text
from .generate import ExtractiveGenerator
from .loader import load_documents
from .store import Index


class RAG:
    def __init__(self, index, generator=None):
        self.index = index
        self.generator = generator if generator is not None else ExtractiveGenerator()

    @classmethod
    def ingest(cls, docs_path, index_path=".index", max_chars=700, overlap_chars=150):
        documents = load_documents(docs_path)
        chunks = [
            {"source": document["source"], "chunk": position, "text": text}
            for document in documents
            for position, text in enumerate(chunk_text(document["text"], max_chars, overlap_chars))
        ]
        # An index holding nothing loads fine and answers nothing; refuse at the cause.
        if not chunks:
            raise ValueError(f"no readable documents in {docs_path}")

        index = Index().build(chunks)
        index.save(index_path)
        return cls(index)

    @classmethod
    def load(cls, index_path=".index", generator=None):
        return cls(Index.load(index_path), generator)

    def ask(self, question, k=4):
        hits = self.index.search(question, k)
        return {
            "answer": self.generator.answer(question, hits),
            "sources": [
                {"n": number, "source": hit["source"], "chunk": hit["chunk"], "score": hit["score"]}
                for number, hit in enumerate(hits, 1)
            ],
        }
