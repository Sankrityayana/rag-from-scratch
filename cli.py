import argparse
import sys

from rag.pipeline import RAG


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rag", description="A RAG system with no hidden parts.")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="load, chunk and index a folder")
    ingest.add_argument("--docs", default="data/docs")
    ingest.add_argument("--index", default=".index")

    ask = commands.add_parser("ask", help="retrieve and answer")
    ask.add_argument("question")
    ask.add_argument("--index", default=".index")
    ask.add_argument("-k", type=int, default=4)

    args = parser.parse_args(argv)

    if args.command == "ingest":
        rag = RAG.ingest(args.docs, args.index)
        sources = {chunk["source"] for chunk in rag.index.chunks}
        print(f"documents: {len(sources)}")
        print(f"chunks:    {len(rag.index.chunks)}")
        print(f"vocab:     {len(rag.index.vectorizer.vocab)} terms")
        print(f"index:     {args.index}")
        return 0

    rag = RAG.load(args.index)
    result = rag.ask(args.question, args.k)

    print(result["answer"])
    print("\nretrieved:")
    for source in result["sources"]:
        print(f"  [{source['n']}] {source['source']}  chunk {source['chunk']}  score {source['score']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
