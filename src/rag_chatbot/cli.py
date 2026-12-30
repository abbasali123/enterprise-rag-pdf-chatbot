"""CLI:  rag ingest file.pdf ... | rag ask "question" | rag docs"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_chatbot.errors import RagError
from rag_chatbot.service import get_service


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Enterprise PDF chatbot")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Ingest one or more PDFs")
    p_ing.add_argument("files", nargs="+", type=Path)
    sub.add_parser("docs", help="List ingested documents")
    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--doc", action="append", dest="docs", help="Restrict to a doc_id")
    args = parser.parse_args(argv)

    try:
        service = get_service()
        if args.cmd == "ingest":
            for path in args.files:
                info = service.ingest_pdf(path.name, path.read_bytes())
                print(f"{info.doc_id}  {info.filename}  {info.pages}p  {info.chunks} chunks")
        elif args.cmd == "docs":
            for d in service.list_documents():
                print(f"{d.doc_id}  {d.filename}  {d.pages}p  {d.chunks} chunks")
        else:
            answer = service.ask(args.question, doc_ids=args.docs)
            print(answer.answer)
            for c in answer.citations:
                print(f"  [{c.n}] {c.filename} p.{c.page}", file=sys.stderr)
    except (RagError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
