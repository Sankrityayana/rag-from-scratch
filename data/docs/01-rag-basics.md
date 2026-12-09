# Retrieval Augmented Generation: the basics

A language model answers from its training weights. Retrieval Augmented
Generation puts a search step in front of it: the question is used to find
passages in your own corpus, those passages go into the prompt, and the model
answers from them. The point is grounding. A model that never saw your internal
runbook cannot answer from it, and a model asked to answer from memory will
invent a plausible one instead.

## The four stages

Every RAG system is the same four stages. Load: read the documents into plain
text. Chunk: cut that text into passages small enough to embed and cite. Embed:
turn each passage into a vector. Retrieve: turn the question into a vector and
keep the k passages with the highest cosine similarity.

Generation is a fifth stage bolted on the end. It is the part everyone talks
about and the part that breaks least often.

## Chunking

Chunking decides the retrieval unit. Too small and a passage loses the context
that makes it meaningful; too large and one vector has to represent several
unrelated ideas, so it matches nothing well. Splitting on paragraph boundaries
and keeping chunks between 500 and 1000 characters is the default that survives
contact with real documents. Overlap of one or two sentences at each boundary
stops an answer from being cut in half, at the cost of some duplicate text in
the index.

Character counts are a proxy. Tokens are the real budget for an embedding
model, roughly four characters per token in English.

## Embeddings and cosine similarity

An embedding maps text to a fixed length vector so that similar meaning lands
in similar directions. Cosine similarity measures the angle between two
vectors, ignoring magnitude, which is why vectors are normalised to unit length
before indexing: the dot product then equals the cosine and search becomes one
matrix multiply.

Classic TF-IDF is an embedding too, a sparse one built from word counts and
inverse document frequency. It matches on words rather than meaning, so it
misses paraphrases but needs no model, no GPU and no network. Dense models from
sentence-transformers handle paraphrase better and cost a download and a forward
pass per chunk.

## Top-k and reranking

Retrieval returns k candidates, usually 3 to 10. More candidates raise the odds
the answer is present and lower the odds the model stays focused, so the useful
pattern is retrieve wide and rerank narrow. A cross-encoder reranker scores each
question and passage pair together and is much more accurate than vector
similarity, and much slower, which is why it runs on 50 candidates and not on
50,000.

## Evaluation

Retrieval and generation fail differently and must be measured separately.
Hit rate at k, written hit@k, is the share of questions where the correct
source document appears in the top k retrieved chunks. It measures retrieval
alone and needs no model to compute. Faithfulness measures whether the answer
is supported by the retrieved context, which is the only defence against
hallucination. Answer relevance measures whether the answer addresses the
question at all.

A fixed set of twenty questions with known source documents beats any amount of
intuition. Without it every change to chunk size or k is a guess.

## What goes wrong

Retrieval returns nothing relevant because the corpus never contained the
answer. Retrieval returns the right chunk and the model ignores it. Chunking
splits a table from its header. The question uses vocabulary the documents do
not, which is a synonym problem that dense embeddings solve and TF-IDF cannot.
Fixing the wrong one of these wastes weeks.
