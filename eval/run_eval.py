#!/usr/bin/env python3
# Retrieval and refusal quality over a fixed question set; exits 1 on any regression.

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.pipeline import RAG


def score(rag, item, k):
    result = rag.ask(item["question"], k)
    refused = result["answer"].startswith("No passage")
    sources = [source["source"] for source in result["sources"]]
    context = " ".join(
        chunk["text"] for chunk in rag.index.chunks if chunk["source"] in set(sources)
    ).lower()

    expected = item["expect"]
    if expected == "refuse":
        return refused, "-"
    if expected == "miss":
        # A paraphrase the index cannot bridge: refusing or missing is the correct outcome.
        return refused or item["source"] not in sources, "-"
    if refused or item["source"] not in sources:
        return False, "-"
    if not all(term.lower() in context for term in item["terms"]):
        return False, sources.index(item["source"]) + 1
    return True, sources.index(item["source"]) + 1


def sweep(args):
    # Re-ingest at several chunk sizes and report hit@k for each.
    import tempfile

    questions = json.loads(Path(args.questions).read_text())
    print(f"{'chars':>6}{'chunks':>8}{'hit@k':>8}{'refusals':>10}{'behaviour':>11}")
    print("-" * 44)
    for size in (400, 700, 1200):
        with tempfile.TemporaryDirectory() as tmp:
            rag = RAG.ingest(args.docs, Path(tmp) / "idx", max_chars=size)
            results = [score(rag, item, args.k) for item in questions]
            hits = sum(1 for (ok, _), item in zip(results, questions) if ok and item["expect"] == "hit")
            answerable = sum(1 for item in questions if item["expect"] == "hit")
            refusals = sum(
                1 for (ok, _), item in zip(results, questions) if item["expect"] == "refuse" and ok
            )
            wanted = sum(1 for item in questions if item["expect"] == "refuse")
            print(f"{size:>6}{len(rag.index.chunks):>8}{hits:>5}/{answerable:<3}{refusals:>8}/{wanted:<2}{sum(ok for ok, _ in results):>9}/{len(questions)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="eval")
    parser.add_argument("--index", default=".index")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--docs", default="data/docs")
    parser.add_argument("--sweep", action="store_true", help="compare chunk sizes")
    args = parser.parse_args(argv)

    if args.sweep:
        return sweep(args)

    questions = json.loads(Path(args.questions).read_text())
    rag = RAG.load(args.index)

    print(f"{'':3}{'expect':7}{'rank':>5}  question")
    print("-" * 78)
    passed = 0
    ranks = []
    results = []
    for item in questions:
        ok, rank = score(rag, item, args.k)
        results.append(ok)
        passed += ok
        if isinstance(rank, int):
            ranks.append(rank)
        print(f"{'OK ' if ok else 'XX '}{item['expect']:7}{str(rank):>5}  {item['question'][:52]}")

    answerable = sum(1 for item in questions if item["expect"] == "hit")
    refusals = sum(1 for item in questions if item["expect"] == "refuse")
    mean_rank = sum(ranks) / len(ranks) if ranks else 0
    print("-" * 78)
    print(f"hit@{args.k}        {sum(1 for r in ranks if r == 1)}/{answerable} answerable, mean rank {mean_rank:.2f}")
    print(f"refusals     {refusals - sum(1 for i, item in enumerate(questions) if item['expect'] == 'refuse' and not results[i])}/{refusals} correct")
    print(f"behaviour    {passed}/{len(questions)}")
    return 0 if passed == len(questions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
