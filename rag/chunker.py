"""Read files as lines and split them into chunks that follow function/heading boundaries."""
from __future__ import annotations

import re

MAX_LINE = 2000  # longer lines (minified code, data blobs) are clipped

_SECRET = re.compile(
    r"sk-ant-[A-Za-z0-9_\-]{16,}|sk-[A-Za-z0-9_\-]{24,}|sk_[A-Za-z0-9]{32,}"
    r"|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}"
    r"|xox[abprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{30,}|\b\d{8,10}:[A-Za-z0-9_\-]{35}\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def redact(text: str) -> str:
    """Blank out things that look like API keys before text is stored or returned."""
    return _SECRET.sub("[redacted]", text)


def clip(line: str) -> str:
    return line if len(line) <= MAX_LINE else line[:MAX_LINE] + " …"


def _docx_lines(path: str) -> list:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = docx.Document(path)
    out = []
    try:
        for el in doc.element.body.iterchildren():
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "p":
                out.extend(Paragraph(el, doc).text.splitlines() or [""])
            elif tag == "tbl":
                for row in Table(el, doc).rows:
                    cells = []
                    for cell in row.cells:
                        text = " ".join(cell.text.split())
                        if not cells or cells[-1] != text:  # merged cells repeat
                            cells.append(text)
                    out.append(" | ".join(cells))
    except Exception:
        out = []
        for para in doc.paragraphs:
            out.extend(para.text.splitlines() or [""])
    return out


def read_lines(path) -> list:
    """File -> list of lines. Line numbers everywhere in claude-rag refer to this list."""
    path = str(path)
    if path.lower().endswith(".docx"):
        return _docx_lines(path)
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="ignore")
    else:
        text = raw.decode("utf-8-sig", errors="ignore")
    if "\x00" in text[:2000]:
        return []  # binary
    return text.splitlines()


_LUA = [
    re.compile(r"^(\s*)(?:local\s+)?function\s+([\w.:]+)"),
    re.compile(r"^(\s*)(?:local\s+)?([\w.]+)\s*=\s*function\b"),
]
_PY = [re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)"), re.compile(r"^(\s*)class\s+(\w+)")]
_JS = [
    re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?(?:async\s+)?function\*?\s+(\w+)"),
    re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?class\s+(\w+)"),
    re.compile(
        r"^(\s*)(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?"
        r"(?:function\b|\([^)]*\)\s*=>|\w+\s*=>)"
    ),
]
_MD = [re.compile(r"^()#{1,6}\s+(.+?)\s*#*\s*$")]
PATTERNS = {
    ".lua": _LUA, ".luau": _LUA, ".py": _PY, ".md": _MD,
    ".js": _JS, ".mjs": _JS, ".cjs": _JS, ".ts": _JS, ".jsx": _JS, ".tsx": _JS,
}


def symbols(lines: list, ext: str) -> list:
    """[(line_number, indent, name)] for every function/class/heading found."""
    patterns = PATTERNS.get(ext)
    out = []
    if not patterns:
        return out
    for i, line in enumerate(lines, 1):
        head = line[:400]
        for p in patterns:
            m = p.match(head)
            if m:
                out.append((i, len(m.group(1).expandtabs(4)), m.group(2)[:60]))
                break
    return out


_CAMEL = re.compile(r"\b[A-Za-z][a-z0-9]+(?:[A-Z][a-z0-9]*)+\b")
_PARTS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def split_ident(word: str) -> list:
    """runTool -> ['run', 'Tool']"""
    return _PARTS.findall(word)


def _extras(text: str) -> str:
    """Words hidden inside camelCase names, so 'run tool' can find runTool."""
    seen, order = set(), []
    for word in _CAMEL.findall(text):
        for part in split_ident(word):
            part = part.lower()
            if len(part) > 1 and part not in seen:
                seen.add(part)
                order.append(part)
        if len(order) > 300:
            break
    return " ".join(order)


def chunk(lines: list, ext: str, chunk_lines: int = 50, overlap: int = 8, chunk_chars: int = 2400) -> list:
    """Split into chunks: whole functions/sections packed together up to the size limits,
    oversized ones cut into overlapping windows. A chunk's text is exactly lines[lo-1:hi]."""
    n = len(lines)
    if n == 0:
        return []
    lines = [redact(clip(l)) for l in lines]
    pre = [0]
    for l in lines:
        pre.append(pre[-1] + len(l) + 1)

    def fits(a, b):
        return (b - a + 1) <= chunk_lines and (pre[b] - pre[a - 1]) <= chunk_chars

    syms = symbols(lines, ext)
    max_indent = 4 if ext == ".py" else 0
    cuts = sorted({ln for ln, indent, _ in syms if indent <= max_indent and ln > 1})
    bounds = [1] + cuts + [n + 1]
    ranges, cur = [], None
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1] - 1
        if cur and fits(cur[0], b):
            cur = (cur[0], b)
            continue
        if cur:
            ranges.append(cur)
            cur = None
        if fits(a, b):
            cur = (a, b)
            continue
        start = a
        while start <= b:  # oversized segment -> sliding windows
            end = start
            while end + 1 <= b and fits(start, end + 1):
                end += 1
            ranges.append((start, end))
            if end >= b:
                break
            start = max(end + 1 - min(overlap, (end - start + 1) // 4), start + 1)
    if cur:
        ranges.append(cur)

    out = []
    for a, b in ranges:
        text = "\n".join(lines[a - 1 : b])
        if not text.strip():
            continue
        inside = [name for ln, _, name in syms if a <= ln <= b]
        if not inside:
            before = [name for ln, _, name in syms if ln < a]
            inside = [before[-1]] if before else []
        out.append({"lo": a, "hi": b, "symbol": ", ".join(inside[:4]), "text": text, "extra": _extras(text)})
    return out
