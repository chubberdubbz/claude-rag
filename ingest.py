"""Command line for the index.

  python ingest.py                     update the index (new, changed and deleted files)
  python ingest.py --full              rebuild from scratch
  python ingest.py --watch             keep updating every few seconds until Ctrl+C
  python ingest.py search "question"   try a search   [-k 5] [--max-tokens 1200] [--path part]
  python ingest.py stats               index size and tokens saved
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag import Retriever  # noqa: E402


def report(r):
    print(f"{r['indexed']} files indexed, {r['removed']} removed -> {r['files']} files, "
          f"{r['chunks']} chunks, {r['embedded']} embedded")
    for e in r["errors"]:
        print("  skipped", e)


def main():
    try:  # Windows consoles default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="claude-rag index")
    ap.add_argument("command", nargs="?", default="index", choices=["index", "search", "stats"])
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--path", default="")
    a = ap.parse_args()

    rag = Retriever()
    if a.command == "stats":
        print(rag.stats())
    elif a.command == "search":
        rag.embedder.load()
        rag.refresh(force=True, wait=True)
        print(rag.context(a.query, a.max_tokens or None, a.k, a.path))
    else:
        report(rag.refresh(force=True, full=a.full, wait=True))
        if rag.embedder.error:
            print("semantic search off:", rag.embedder.error)
        while a.watch:
            time.sleep(5)
            r = rag.refresh(force=True, wait=True)
            if r["indexed"] or r["removed"]:
                report(r)


if __name__ == "__main__":
    main()
