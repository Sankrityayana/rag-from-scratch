# Build Your First RAG System From Scratch

A document question-answering system with no frameworks. Chunking, TF-IDF,
cosine search and a vector store written by hand — about 420 lines of Python,
plus 87 tests that check it.

Point it at a folder, ask a question, get an answer with the passage it came from.

```
$ python cli.py ingest --docs data/docs
documents: 3
chunks:    19
vocab:     581 terms
index:     .index

$ python cli.py ask "Which KQL operator aggregates rows into groups?"
summarize aggregates: summarize count() by UserPrincipalName groups rows and returns
one row per user, and bin(TimeGenerated, 1h) buckets a time column into hourly
slots. [1] where filters rows and is almost always the first operator... [1]

retrieved:
  [1] 02-sentinel-kql.md  chunk 1  score 0.268
  [2] 02-sentinel-kql.md  chunk 0  score 0.109
```

## How it works

```
files → loader → chunker → TF-IDF fit → matrix (n × vocab) → .index/
                                ↑                                  ↓
                          question → same vectorizer → cosine → top k → answer + citations
```

Five stages, one file each:

| File | Job |
|---|---|
| `rag/loader.py` | files → `{source, text}`; skips binary, oversized, and anything outside the folder |
| `rag/chunk.py` | text → passages of ≤700 chars, split at paragraph then sentence boundaries, with sentence overlap |
| `rag/embed.py` | passages → TF-IDF vectors, L2-normalised so a dot product is a cosine |
| `rag/store.py` | vectors → searchable index; saves and loads from `.index/` |
| `rag/generate.py` | passages + question → an answer built from the sentences already there |
| `rag/pipeline.py` | `RAG.ingest()` and `RAG.ask()` — the whole surface |

## Quick start

```bash
pip install -r requirements.txt
python cli.py ingest --docs data/docs      # build .index/
python cli.py ask "how large should a chunk be?"
```

Use your own documents by pointing `--docs` at a folder of `.md`, `.txt`, `.rst`
or `.markdown`. Re-run `ingest` after changing the corpus.

## What the evaluation says

13 questions over the 3 sample documents, run with `python eval/run_eval.py`:

| Metric | Result |
|---|---|
| hit@4, rank 1 | 10/10 answerable questions |
| Refusals | 2/2 unanswerable questions correctly refused |
| Predicted miss | 1/1 — a paraphrase the index cannot bridge, by design |
| Behaviour correct | 13/13 |

Chunk size was measured, not guessed. `python eval/run_eval.py --sweep`:

```
 chars  chunks   hit@k  refusals  behaviour
   400      32   10/10        2/2        13/13
   700      19   10/10        2/2        13/13
  1200      10   10/10        0/2        11/13
```

400 and 700 tie; at 1200 the refusal check breaks because larger chunks contain
more of the question's words. 700 stays.

## What this cannot do

- **No paraphrase.** TF-IDF matches words, not meaning. "How do I stop an
  intrusion spreading" does not find "containment". That is the known cost of
  skipping an embedding model.
- **No PDF support.** `.md`, `.txt`, `.rst`, `.markdown` only.
- **English-centric splitting.** Sentences end at `.` `!` `?` followed by a
  space. Devanagari (`।`) and CJK (`。`) documents chunk at character offsets.
- **Extractive answers.** Sentences are selected, never written. The answer is
  stitched prose, not a summary.
- **No incremental indexing.** Every `ingest` rebuilds the whole index.
- **No cap on the number of files.** One 20 MB file is limited; ten thousand
  small ones are not. A large corpus will exhaust memory during ingest.
- **No metadata filters, no reranking, no hybrid search.**
- **Refusal is a threshold**, calibrated on this corpus at 700-char chunks.
  Change the chunk size and re-measure it.

## Security notes

| Handled | How |
|---|---|
| Path escape | each file is resolved and rejected if it lands outside the docs root |
| Symlink loops | directory symlinks are not followed |
| Resource exhaustion | 20 MB per file, 500 chunks per document |
| Binary files | rejected on a NUL byte in the first 8 KB |
| Terminal and tokenizer injection | C0/C1 controls, BOM, zero-width and bidi characters stripped at load |
| Secrets in the index | the suffix allowlist rejects extensionless files like `.env` |
| Index tampering | `npz` + `json`, never `pickle` — loading an index cannot execute code |

Not defended: prompt injection in document text (no reliable fix exists), and
the index is plaintext at rest — ingested documents are readable in `.index/`.

## Why TF-IDF

Deterministic, explainable, offline, no model to download, and strong on the
exact tokens security documents are full of — `EventID 4624`, `T1566`,
`mv-expand`, CVE ids. The cost is paraphrase, above.

Swapping in a dense model touches `rag/embed.py` and nothing else.

## Layout

```
rag-from-scratch/
├── cli.py               ingest | ask
├── rag/                 the six modules above
├── data/docs/           3 sample documents
├── eval/                questions.json, run_eval.py
├── tests/               one file per module, 87 cases
└── requirements.txt     numpy
```

## Running the tests

```bash
python -m pytest tests/ -q
```

87 tests, 100% branch coverage on every module in `rag/`.

## Licence

MIT — see `LICENSE`.
