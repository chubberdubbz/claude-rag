"""claude-rag server.

  python server.py               MCP server over stdio (what the Claude desktop app launches)
  python server.py --http 8765   the same index as a local HTTP API for your own bots
"""
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

INSTRUCTIONS = (
    "Local index of the user's files. Call search before opening any file and read only the line "
    "ranges it returns (get_lines). outline maps a file; grep finds exact names. Paths in results "
    "are short aliases that every tool here accepts. Handoffs between chats: handoffs lists unread "
    "ones; handoff_done archives them once dealt with; save_note writes one (keep it short)."
)

_rag = None


def rag():
    global _rag
    if _rag is None:
        from rag import Retriever

        _rag = Retriever()
        _rag.embedder.warm()
    return _rag


def _run(fn):
    """Tools answer with a short error line instead of a stack trace (details go to server.log)."""
    try:
        return fn()
    except ValueError as e:  # expected: bad path, outside the indexed folders
        return f"Error: {e}"
    except Exception as e:
        traceback.print_exc()
        return f"Error: {e}"


def _reindex(full):
    r = rag().refresh(force=True, full=full)
    out = (f"{r['indexed']} files re-indexed, {r['removed']} removed. "
           f"Total {r['files']} files / {r['chunks']} chunks.")
    if r["pending_embeddings"]:
        out += f" {r['pending_embeddings']} chunks still embedding in the background."
    if r["errors"]:
        out += " Skipped: " + "; ".join(r["errors"][:5])
    return out


def build_mcp():
    try:
        from mcp.server.mcpserver import MCPServer as Server  # mcp 2.x
    except ImportError:
        from mcp.server.fastmcp import FastMCP as Server  # mcp 1.x
    try:
        mcp = Server("claude-rag", instructions=INSTRUCTIONS)
    except TypeError:
        mcp = Server("claude-rag")

    def tool(fn):
        try:  # plain-text results: no JSON wrapper, no escaped newlines
            return mcp.tool(structured_output=False)(fn)
        except TypeError:
            return mcp.tool()(fn)

    @tool
    def search(query: str, k: int = 5, max_tokens: int = 1200, path: str = "") -> str:
        """Find the most relevant excerpts in the indexed files (keyword + meaning). Returns short
        path:line refs with text, capped at max_tokens. path narrows to files whose path contains it."""
        return _run(lambda: rag().context(query, max_tokens=max_tokens, k=k, path=path))

    @tool
    def get_lines(path: str, start: int = 1, end: int = 0) -> str:
        """Read numbered lines start..end of one file (60 lines if end is omitted, 200 max)."""
        return _run(lambda: rag().get_lines(path, start, end))

    @tool
    def outline(path: str) -> str:
        """List a file's functions/classes/headings with line numbers, plus its size."""
        return _run(lambda: rag().outline(path))

    @tool
    def grep(pattern: str, path: str = "", max_hits: int = 30) -> str:
        """Exact or regex match (case-insensitive) across indexed files. Returns path:line: text."""
        return _run(lambda: rag().grep(pattern, path, max_hits))

    @tool
    def reindex(full: bool = False) -> str:
        """Re-scan the folders in config.yaml now (searches already do this automatically)."""
        return _run(lambda: _reindex(full))

    @tool
    def save_note(title: str, text: str) -> str:
        """Save a short note (decisions, state, next steps) so a later chat can find it. For work another
        chat must pick up, start the title with "HANDOFF:". Keep it under ~250 words: what changed,
        exact file paths or links, what was approved, what to do next."""
        return _run(lambda: rag().save_note(title, text))

    @tool
    def handoffs(limit: int = 20) -> str:
        """Unread handoffs from other chats, newest first, one line each. Read one with get_lines
        notes/<file>; archive it with handoff_done when it has been dealt with."""
        return _run(lambda: rag().handoffs(limit))

    @tool
    def handoff_done(names: str) -> str:
        """Archive handoffs that have been dealt with (they stay searchable, ranked lower).
        names: file names from the handoffs list, comma-separated, or 'all'."""
        return _run(lambda: rag().handoff_done(names))

    @tool
    def stats() -> str:
        """Index size and an estimate of tokens saved so far."""
        return _run(lambda: rag().stats())

    return mcp


def serve_http(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            num = lambda key, default: int(q.get(key, default))
            try:
                r = rag()
                if url.path == "/search":
                    hits = r.search(q.get("q", ""), num("k", 5), num("max_tokens", 0) or None, q.get("path", ""))
                    body = {"hits": hits, "tokens": sum(h["tokens"] for h in hits)}
                elif url.path == "/context":
                    body = {"context": r.context(q.get("q", ""), num("max_tokens", 0) or None, num("k", 5),
                                                 q.get("path", ""))}
                elif url.path == "/lines":
                    body = {"text": r.get_lines(q.get("path", ""), num("start", 1), num("end", 0))}
                elif url.path == "/outline":
                    body = {"text": r.outline(q.get("path", ""))}
                elif url.path == "/grep":
                    body = {"text": r.grep(q.get("pattern", ""), q.get("path", ""), num("max_hits", 30))}
                elif url.path == "/handoffs":
                    body = {"text": r.handoffs(num("limit", 20))}
                elif url.path == "/stats":
                    body = {"text": r.stats()}
                elif url.path == "/reindex":
                    body = {"text": _reindex(q.get("full") in ("1", "true"))}
                else:
                    body = {"endpoints": ["/search?q=", "/context?q=", "/lines?path=", "/outline?path=",
                                          "/grep?pattern=", "/handoffs", "/stats", "/reindex"]}
                code = 200
            except Exception as e:
                code, body = 400, {"error": str(e)}
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    rag().refresh(force=True)
    print(f"claude-rag http://127.0.0.1:{port}  (local only; Ctrl+C to stop)", file=sys.stderr)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    if "--http" in sys.argv:
        i = sys.argv.index("--http")
        serve_http(int(sys.argv[i + 1]) if len(sys.argv) > i + 1 else 8765)
        return
    # stdio mode: stdout belongs to the protocol, so everything else goes to server.log
    path = os.path.join(HERE, "server.log")
    big = os.path.exists(path) and os.path.getsize(path) > 500_000
    log = open(path, "w" if big else "a", encoding="utf-8", buffering=1)
    sys.stderr = log
    sys.excepthook = lambda t, v, tb: traceback.print_exception(t, v, tb, file=log)
    print("--- start", sys.executable, sys.version.split()[0], file=log)
    mcp = build_mcp()
    try:
        rag()
    except Exception:
        traceback.print_exc()
    mcp.run()


if __name__ == "__main__":
    main()
