import math
import re
from collections import Counter

import numpy as np

# Function words carry no signal and dominate short chunks.
_WORDS = (
    "a an the and or but if then than that this these those of in on at to for from by "
    "with as is are was were be been being it its i you he she they we not no do does did "
    "have has had can could should would will may might must about into over under again "
    "more most some such only own same so too very just there here what which who whom "
    "how why when where all any both each few other"
)
STOPWORDS = frozenset(_WORDS.split())

# KQL operators that read as English function words; dropping them loses operator questions.
KQL_OPERATORS = {"where", "by", "on", "in", "has", "not"}
STOPWORDS = STOPWORDS - KQL_OPERATORS

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    # Stopwords are dropped here so the query and the corpus always share a vocabulary.
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


class TfidfVectorizer:
    def __init__(self):
        self.vocab = {}
        self.idf = np.zeros(0)

    def fit(self, docs):
        doc_freq = Counter()
        for doc in docs:
            doc_freq.update(set(tokenize(doc)))
        terms = sorted(doc_freq)
        self.vocab = {term: i for i, term in enumerate(terms)}
        n = max(len(docs), 1)
        # Smoothed: a term in every document approaches 1, a rare term climbs.
        self.idf = np.array([math.log((1 + n) / (1 + doc_freq[t])) + 1.0 for t in terms])
        return self

    def transform(self, docs):
        matrix = np.zeros((len(docs), len(self.vocab)))
        for row, doc in enumerate(docs):
            for term, count in Counter(tokenize(doc)).items():
                col = self.vocab.get(term)
                if col is not None:
                    # Sublinear: ten repeats are not ten times as important.
                    matrix[row, col] = (1.0 + math.log(count)) * self.idf[col]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)
