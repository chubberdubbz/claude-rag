"""Retriever: keeps the index fresh and answers searches inside a token budget."""
from __future__ import annotations

import datetime
import fnmatch
import os
import re
import threading
import time
from pathlib import Path

from . import config as _config
from .chunker import chunk, clip, read_lines, redact, split_ident, symbols
from .embed import Embedder
from .store import Store
from .tokens import estimate

ARCHIVE = "archive"  # subfolder of notes/ that handoff_done moves finished handoffs into

_STOP = set(
    "a an and are as at be by do does for from get how i in is it my of on or that the this to "
    "was what when where which who why with you your".split()
)


def query_tokens(query: str) -> list:
    """Lower-cased search words; camelCase names also contribute their parts."""
    seen, out = set(), []
    for word in re.findall(r"[A-Za-z0-9]+", query):
        for part in [word] + split_ident(word):
            part = part.lower()
            if len(part) > 1 and part not in seen:
                seen.add(part)
                out.append(part)
    kept = [t for t in out if t not in _STOP]
    return (kept or out)[:16]


def format_hits(hits: list) -> str:
    """Compact text block for a prompt: numbered excerpts, then one-line pointers."""
    if not hits:
        return "No matches."
    out, more = [], []
    for h in hits:
        ref = f"{h['path']}:{h['start']}-{h['end']}" + (f" ({h['symbol']})" if h["symbol"] else "")
        if not h["text"]:
            more.append(ref)
            continue
        note = f" [cut - continues to line {h['full_end']}]" if h.get("truncated") else ""
        out.append(f"[{len(out) + 1}] {ref}{note}\n{h['text']}")
    if more:
        out.append("Also relevant (use get_lines): " + "; ".join(more))
    return "\n\n".join(out)


class Retriever:
    def __init__(self, config=None, embedder=None, use_fts: bool = True):
        self._source = config
        self.cfg = cfg = _config.load(config)
        self._stamp = self._config_stamp()
        Path(cfg["index_dir"]).mkdir(parents=True, exist_ok=True)
        self.store = Store(Path(cfg["index_dir"]) / "rag.db", use_fts=use_fts)
        self.embedder = embedder or Embedder(cfg["embeddings"], cfg["embed_model"], cfg["embed_cache_dir"])
        self._set_roots()
        self._lock = threading.RLock()
        self._checked = 0.0
        self._mat = (None, None, None)  # (index revision, chunk ids, vector matrix)
        self._filler = None

    # ----------------------------------------------------------------- config
    def _set_roots(self):
        self.roots = []  # (alias, real path) - the alias is the short name shown in results
        used, seen = set(), set()
        for folder in self.cfg["folders"] + [str(self.cfg["notes_dir"])]:
            real = os.path.realpath(os.path.expanduser(folder))
            if os.path.normcase(real) in seen:
                continue
            seen.add(os.path.normcase(real))
            base = os.path.basename(real.rstrip("\\/")) or "root"
            alias, i = base, 2
            while alias.lower() in used:
                alias, i = f"{base}~{i}", i + 1
            used.add(alias.lower())
            self.roots.append((alias, real))

    def _config_stamp(self):
        if isinstance(self._source, dict):
            return None
        path = self._source or os.environ.get("CLAUDE_RAG_CONFIG") or _config.ROOT / "config.yaml"
        try:
            return os.stat(path).st_mtime_ns
        except OSError:
            return None

    def _reload_config(self) -> bool:
        """Pick up edits to config.yaml (new folders, file types) without a restart."""
        stamp = self._config_stamp()
        if stamp == self._stamp:
            return False
        try:
            cfg = _config.load(self._source)
        except Exception:
            return False  # half-saved or invalid file: keep the current settings
        cfg["index_dir"] = self.cfg["index_dir"]
        self.cfg, self._stamp = cfg, stamp
        self._set_roots()
        return True

    # ------------------------------------------------------------------ paths
    def _readable(self, real: str):
        """Display path if `real` is a file claude-rag is allowed to read, else None."""
        key = os.path.normcase(real)
        for alias, root in self.roots:
            prefix = root.rstrip("\\/") + os.sep
            if not key.startswith(os.path.normcase(prefix)):
                continue
            parts = real[len(prefix):].replace(os.sep, "/").split("/")
            name = parts[-1].lower()
            if any(p in self.cfg["ignore_dirs"] for p in parts[:-1]):
                return None
            if os.path.splitext(name)[1] not in self.cfg["extensions"]:
                return None
            if any(fnmatch.fnmatch(name, pat) for pat in self.cfg["ignore_files"]):
                return None
            return f"{alias}/{'/'.join(parts)}"
        return None

    def resolve(self, path: str):
        """'Alias/sub/file.py', a unique path ending, or an absolute path -> (real path, display path).
        Raises ValueError for anything outside the indexed folders."""
        s = str(path).strip().strip("\"'")
        candidates = []
        if os.path.isabs(s) or re.match(r"^[A-Za-z]:[\\/]", s):
            candidates.append(s)
        else:
            norm = s.replace("\\", "/")
            while norm.startswith("./"):
                norm = norm[2:]
            head, _, rest = norm.partition("/")
            for alias, root in self.roots:
                if rest and alias.lower() == head.lower():
                    candidates.append(os.path.join(root, *rest.split("/")))
            ends = [r for r in self.store.file_rows("%" + norm) if r[0] == norm or r[0].endswith("/" + norm)]
            if len(ends) == 1:
                candidates.append(ends[0][1])
        for cand in candidates:
            real = os.path.realpath(cand)
            display = self._readable(real)
            if display and os.path.isfile(real):
                return real, display
        raise ValueError(f"'{path}' is not a readable file inside an indexed folder")

    def _walk(self):
        cfg, seen = self.cfg, set()
        limit = float(cfg["max_file_mb"]) * 1e6
        for alias, root in self.roots:
            if not os.path.isdir(root):
                continue
            for folder, dirs, names in os.walk(root):
                dirs[:] = [d for d in dirs if d not in cfg["ignore_dirs"]]
                for name in names:
                    low = name.lower()
                    if os.path.splitext(low)[1] not in cfg["extensions"]:
                        continue
                    if any(fnmatch.fnmatch(low, pat) for pat in cfg["ignore_files"]):
                        continue
                    full = os.path.join(folder, name)
                    try:
                        st = os.stat(full)
                    except OSError:
                        continue
                    key = os.path.normcase(os.path.realpath(full))
                    if st.st_size > limit or key in seen:
                        continue
                    seen.add(key)
                    rel = os.path.relpath(full, root).replace(os.sep, "/")
                    yield f"{alias}/{rel}", full, f"{st.st_mtime_ns}:{st.st_size}"

    # --------------------------------------------------------------- indexing
    def refresh(self, force: bool = False, full: bool = False, wait: bool = False):
        """Re-index new/changed files and drop deleted ones. Cheap when nothing changed.
        Called automatically by search (at most every `refresh_seconds`).
        wait=True also blocks until embeddings are written (CLI); otherwise they fill in the background."""
        with self._lock:
            now = time.time()
            force = self._reload_config() or force
            if not (force or full) and now - self._checked < float(self.cfg["refresh_seconds"]):
                return None
            self._checked = now
            rbx_errors = self._sync_roblox()
            if full:
                self.store.clear()
            known = self.store.files()
            seen, indexed, errors = set(), 0, rbx_errors
            for display, full_path, sig in self._walk():
                seen.add(display)
                if known.get(display) == sig:
                    continue
                try:
                    lines = read_lines(full_path)
                    ext = os.path.splitext(full_path)[1].lower()
                    parts = chunk(lines, ext, int(self.cfg["chunk_lines"]), int(self.cfg["overlap_lines"]),
                                  int(self.cfg["chunk_chars"]))
                    tokens = sum(min(len(l), 2000) + 1 for l in lines) // 4
                    self.store.replace_file(display, full_path, sig, tokens, len(lines), parts)
                    indexed += 1
                except Exception as e:
                    errors.append(f"{display}: {type(e).__name__}: {e}")
            removed = [p for p in known if p not in seen]
            for p in removed:
                self.store.remove_file(p)
            if indexed or removed or full:
                self.store.bump()
        pending = self._embed_pending(wait)
        files, tokens, chunks, vecs = self.store.totals()
        return {"indexed": indexed, "removed": len(removed), "files": files, "chunks": chunks,
                "embedded": vecs, "pending_embeddings": pending, "errors": errors}

    def _sync_roblox(self) -> list:
        """Re-extract configured Roblox exports whose file changed since the last extraction."""
        errors = []
        for item in self.cfg.get("roblox_exports") or []:
            try:
                src, dest = str(item["file"]), str(item["dest"])
                if not os.path.isfile(src):
                    continue
                stamp = str(os.stat(src).st_mtime_ns)
                key = "rbx:" + os.path.normcase(os.path.realpath(src))
                if self.store.get(key) == stamp:
                    continue
                from .roblox import extract

                extract(src, dest)
                self.store.set(key, stamp)
            except Exception as e:
                errors.append(f"roblox export {item}: {type(e).__name__}: {e}")
        return errors

    def _embed_pending(self, wait: bool) -> int:
        emb = self.embedder
        if not emb.enabled:
            return 0
        if self.store.get("embed_model") != emb.model:
            self.store.clear_vecs()
            self.store.set("embed_model", emb.model)
            self.store.bump()
        pending = self.store.count_missing()
        if not pending:
            return 0
        if wait:
            self._fill()
            return self.store.count_missing()
        if not (self._filler and self._filler.is_alive()):
            self._filler = threading.Thread(target=self._fill, daemon=True)
            self._filler.start()
        return pending

    def _fill(self):
        emb = self.embedder
        if not emb.load():
            return
        while True:
            rows = self.store.missing(64)
            if not rows:
                break
            try:
                vecs = emb.embed([f"{r[1]} {r[2]}\n{r[3]}"[:2000] for r in rows])
            except Exception as e:
                emb.error, emb.enabled = f"{type(e).__name__}: {e}"[:300], False
                break
            self.store.set_vecs((r[0], v.tobytes()) for r, v in zip(rows, vecs))
            self.store.bump()

    # ---------------------------------------------------------------- ranking
    def _matrix(self):
        import numpy as np

        rev = self.store.get("rev", "0")
        if self._mat[0] != rev:
            rows = self.store.vectors()
            size = len(rows[0][1]) if rows else 0
            rows = [r for r in rows if len(r[1]) == size]
            ids = mat = None
            if rows:
                ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
                mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), size // 4)
            self._mat = (rev, ids, mat)
        return self._mat[1], self._mat[2]

    def _rank(self, query: str, n: int, like: str):
        """Keyword rank + semantic rank, fused (reciprocal rank fusion).
        -> (chunk ids best first, similarities, ids that score close to the best on either ranking)"""
        scores, sims, strong = {}, {}, set()
        keyword = self.store.keyword(query_tokens(query), n, like)
        for rank, (cid, score) in enumerate(keyword):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank)
            if score >= 0.5 * keyword[0][1]:
                strong.add(cid)
        emb = self.embedder
        if emb.ready:
            try:
                import numpy as np

                ids, mat = self._matrix()
                if mat is not None:
                    s = mat @ emb.embed([query])[0]
                    if like:
                        s = np.where(np.isin(ids, self.store.ids_like(like)), s, -1.0)
                    order = np.argsort(-s)[:n]
                    best = float(s[order[0]])
                    for rank, i in enumerate(order):
                        if s[i] < 0 or s[i] < best - 0.2:
                            break
                        cid = int(ids[i])
                        sims[cid] = float(s[i])
                        if s[i] >= best - 0.1:
                            strong.add(cid)
                        scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank)
            except Exception as e:
                emb.error = f"{type(e).__name__}: {e}"[:300]
        else:
            emb.warm()
        marker = f"/{ARCHIVE}/"
        for cid, p in self.store.paths_of(scores).items():
            if marker in p:  # finished handoffs stay searchable but give way to current files
                scores[cid] *= 0.5
                strong.discard(cid)
        return sorted(scores, key=scores.get, reverse=True), sims, strong

    # ----------------------------------------------------------------- search
    def search(self, query: str, k: int = 5, max_tokens: int = None, path: str = "") -> list:
        """Best matching excerpts, capped at max_tokens in total.

        Returns dicts: path, start, end, symbol, text, tokens, truncated. Strong matches carry
        text; weak ones, and anything past the budget, are pointers (text == "") for get_lines.
        `path` narrows the search to files whose path contains it."""
        if not str(query).strip():
            return []
        self.refresh()
        k = max(1, min(int(k), 20))
        budget = int(max_tokens or self.cfg["default_max_tokens"])
        like = ""
        if path:
            try:
                like = self.resolve(path)[1]
            except ValueError:
                like = "%" + str(path).replace("\\", "/").strip("/") + "%"
        ranked, sims, strong = self._rank(query, max(k * 4, 20), like)
        ranked = ranked[: max(k * 3, 15)]
        rows = self.store.chunks(ranked)

        groups = []  # neighbouring chunks of one file are merged into one excerpt
        for cid in ranked:
            row = rows.get(cid)
            if not row:
                continue
            lines = row["text"].split("\n")
            names = [s for s in row["symbol"].split(", ") if s]
            for g in groups:
                if g["path"] == row["path"] and row["lo"] <= g["hi"] + 1 and row["hi"] >= g["lo"] - 1:
                    before = lines[: max(0, g["lo"] - row["lo"])]
                    after = lines[g["hi"] - row["lo"] + 1 :] if row["hi"] > g["hi"] else []
                    g["lines"] = before + g["lines"] + after
                    g["lo"], g["hi"] = min(g["lo"], row["lo"]), max(g["hi"], row["hi"])
                    g["names"] += [s for s in names if s not in g["names"]]
                    g["strong"] = g["strong"] or cid in strong
                    break
            else:
                groups.append({"path": row["path"], "lo": row["lo"], "hi": row["hi"], "lines": lines,
                               "names": names, "sim": sims.get(cid), "anchor": row["lo"],
                               "strong": cid in strong})

        hits, left = [], budget
        groups = groups[:k]
        for n, g in enumerate(groups):
            text = "\n".join(g["lines"])
            names = ", ".join(g["names"][:4])
            head = estimate(f"[9] {g['path']}:{g['lo']}-{g['hi']} ({names})") + 3  # the reference line
            cost = estimate(text) + head
            pointers = (head + 2) * min(3, len(groups) - n - 1)  # room kept for one-line refs to the rest
            hit = {"path": g["path"], "start": g["lo"], "end": g["hi"], "symbol": names,
                   "text": text, "truncated": False, "sim": g["sim"]}
            if hits and not g["strong"]:  # weak match: a one-line pointer, not its text
                if left < head + 2:
                    break
                hit["text"], left = "", left - head - 2
            elif cost <= left:
                left -= cost
            elif left >= 150 + pointers or not hits:
                # not everything fits: start at the best-ranked chunk, not at the top of the merged range
                room, keep, used = max(left - head - 12 - pointers, 40) * 4, [], 0
                tail = g["lines"][g["anchor"] - g["lo"] :]
                for line in tail:
                    if used + len(line) + 1 > room:
                        break
                    keep.append(line)
                    used += len(line) + 1
                keep = keep or [tail[0][:room]]
                hit.update(text="\n".join(keep), start=g["anchor"], end=g["anchor"] + len(keep) - 1,
                           truncated=g["anchor"] + len(keep) - 1 < g["hi"], full_end=g["hi"])
                left = pointers
            elif left >= head + 2:
                hit["text"], left = "", left - head - 2
            else:
                break
            hit["tokens"] = estimate(hit["text"])
            hits.append(hit)

        while hits and not hits[-1]["text"] and estimate(format_hits(hits)) > budget:
            hits.pop()  # long paths can make the pointer list overshoot: trim it to stay under the cap
        self.store.log("search", estimate(format_hits(hits)),
                       self.store.tokens_of({h["path"] for h in hits if h["text"]}))
        return hits

    def context(self, query: str, max_tokens: int = None, k: int = 5, path: str = "") -> str:
        """search() formatted as one text block, ready to drop into a prompt."""
        return format_hits(self.search(query, k=k, max_tokens=max_tokens, path=path))

    # ------------------------------------------------------------- file tools
    def get_lines(self, path: str, start: int = 1, end: int = 0, max_lines: int = 200) -> str:
        """Numbered lines start..end of one file (60 lines by default, never more than max_lines)."""
        self.refresh()
        real, display = self.resolve(path)
        lines = read_lines(real)
        total = len(lines)
        start = max(1, int(start))
        end = min(total, int(end) if int(end) >= start else start + 59, start + max_lines - 1)
        body = "\n".join(f"{start + i}: {redact(clip(l))}" for i, l in enumerate(lines[start - 1 : end]))
        out = f"{display}:{start}-{end} of {total}\n{body}"
        self.store.log("get_lines", estimate(out), sum(min(len(l), 2000) + 1 for l in lines) // 4)
        return out

    def outline(self, path: str) -> str:
        """Functions/classes/headings of a file with line numbers - a map to aim get_lines with."""
        self.refresh()
        real, display = self.resolve(path)
        lines = read_lines(real)
        tokens = sum(min(len(l), 2000) + 1 for l in lines) // 4
        head = f"{display} - {len(lines)} lines, ~{tokens} tokens"
        syms = symbols(lines, os.path.splitext(real)[1].lower())
        if not syms:
            return head + "\n(no functions or headings detected - use search or get_lines)"
        rows = [f"{ln}: {'  ' * min(indent // 4, 4)}{name}" for ln, indent, name in syms[:200]]
        if len(syms) > 200:
            rows.append(f"... {len(syms) - 200} more")
        out = head + "\n" + "\n".join(rows)
        self.store.log("outline", estimate(out), tokens)
        return out

    def grep(self, pattern: str, path: str = "", max_hits: int = 30) -> str:
        """Exact/regex match (case-insensitive) across indexed files -> 'path:line: text'.
        Most recently modified files first, so a capped result shows the newest matches."""
        self.refresh()
        try:
            rx = re.compile(pattern, re.I)
        except re.error:
            rx = re.compile(re.escape(pattern), re.I)
        like = ("%" + path.replace("\\", "/").strip("/") + "%") if path else ""
        out, baseline = [], 0
        for display, real, tokens, _ in self.store.file_rows_recent(like):
            try:
                lines = read_lines(real)
            except Exception:
                continue
            found = False
            for i, line in enumerate(lines, 1):
                if rx.search(line):
                    found = True
                    out.append(f"{display}:{i}: {redact(line.strip()[:200])}")
                    if len(out) >= max_hits:
                        break
            baseline += tokens if found else 0
            if len(out) >= max_hits:
                out.append(f"(first {max_hits} matches - narrow with path= or a longer pattern)")
                break
        text = "\n".join(out) or "No matches."
        self.store.log("grep", estimate(text), baseline)
        return text

    def save_note(self, title: str, text: str) -> str:
        """Write a short markdown note into the notes folder; it is searchable straight away."""
        notes = Path(self.cfg["notes_dir"])
        notes.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "note"
        target = notes / f"{datetime.date.today()}-{slug}.md"
        i = 2
        while target.exists():
            target = notes / f"{datetime.date.today()}-{slug}-{i}.md"
            i += 1
        target.write_text(f"# {title.strip()}\n\n{text.strip()}\n", encoding="utf-8")
        self.refresh(force=True)
        size = estimate(text)
        if size > 400:
            return (f"saved {target.name} (~{size} tokens - long; every chat that reads it pays for that. "
                    "Aim for under ~250 words: what changed, where it is, what to do next.)")
        return f"saved {target.name}"

    # ----------------------------------------------------------------- handoffs
    @staticmethod
    def _note_title(path: Path) -> tuple:
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                head = f.read(1200)
        except OSError:
            return "", ""
        lines = [l.strip() for l in head.splitlines()]
        title = lines[0].lstrip("#").strip() if lines else ""
        body = " ".join(l for l in lines[1:] if l and not l.startswith("#"))
        return title, body

    def _handoff_files(self) -> list:
        """Unread handoffs: notes/*.md whose title or file name says HANDOFF, newest first."""
        notes = Path(self.cfg["notes_dir"])
        if not notes.is_dir():
            return []
        out = []
        for f in notes.glob("*.md"):
            title, body = self._note_title(f)
            if "handoff" in f.name.lower() or title.lower().startswith("handoff"):
                out.append((f, title, body))
        out.sort(key=lambda x: (-x[0].stat().st_mtime, x[0].name))
        return out

    def handoffs(self, limit: int = 20) -> str:
        """Unread handoffs, newest first, one line each."""
        items = self._handoff_files()
        if not items:
            return "No unread handoffs."
        rows = []
        for i, (f, title, body) in enumerate(items[: max(1, int(limit))], 1):
            title = re.sub(r"^handoff\s*[:\-]?\s*", "", title, flags=re.I) or f.stem
            first = re.split(r"(?<=[.!?])\s", body, maxsplit=1)[0][:160]
            tokens = estimate(f.read_text(encoding="utf-8", errors="ignore"))
            rows.append(f"{i}. {f.name}  [{f.name[:10]}, ~{tokens} tok] {title[:90]}" + (f" - {first}" if first else ""))
        more = f"\n...and {len(items) - len(rows)} older (raise limit to see them)" if len(items) > len(rows) else ""
        out = (f"{len(items)} unread handoff(s), newest first. Read one with get_lines notes/<file>; "
               "when it is dealt with, call handoff_done with its file name.\n" + "\n".join(rows) + more)
        self.store.log("handoffs", estimate(out), sum(estimate(f.read_text(encoding="utf-8", errors="ignore"))
                                                     for f, _, _ in items[: len(rows)]))
        return out

    def handoff_done(self, names: str) -> str:
        """Move handoffs into notes/archive/ (still searchable, ranked lower).
        names: 'all', or file names / unique parts of them, separated by commas or new lines."""
        items = [f for f, _, _ in self._handoff_files()]
        wanted = [n.strip() for n in re.split(r"[,\n]", str(names)) if n.strip()]
        if not wanted:
            return "Give file names (from the handoffs list) or 'all'."
        if [w.lower() for w in wanted] == ["all"]:
            chosen, problems = items, []
        else:
            chosen, problems = [], []
            for w in wanted:
                key = os.path.basename(w.replace("\\", "/")).lower()
                hits = [f for f in items if f.name.lower() == key] or [f for f in items if key in f.name.lower()]
                if len(hits) == 1:
                    if hits[0] not in chosen:
                        chosen.append(hits[0])
                else:
                    problems.append(f"'{w}' matched {len(hits)} unread handoffs")
        archive = Path(self.cfg["notes_dir"]) / ARCHIVE
        archive.mkdir(parents=True, exist_ok=True)
        moved = 0
        for f in chosen:
            target, i = archive / f.name, 2
            while target.exists():
                target, i = archive / f"{f.stem}-{i}{f.suffix}", i + 1
            try:
                os.replace(f, target)
                moved += 1
            except OSError as e:
                problems.append(f"{f.name}: {e}")
        if moved:
            self.refresh(force=True)
        left = len(self._handoff_files())
        return f"Archived {moved}; {left} unread left." + (" Not archived: " + "; ".join(problems) if problems else "")

    def stats(self) -> str:
        files, tokens, chunks, vecs = self.store.totals()
        emb = self.embedder
        if emb.ready or (emb.enabled and vecs):
            semantic = f"on ({vecs}/{chunks} chunks embedded)"
        elif emb.enabled:
            semantic = "loading"
        else:
            semantic = "off" + (f" ({emb.error})" if emb.error else "") + " - keyword search only"
        calls, returned, baseline = self.store.usage()
        out = [f"Index: {files} files, {chunks} chunks, ~{tokens:,} tokens of source. Semantic search: {semantic}."]
        if calls:
            saved = f" ({100 - round(100 * returned / baseline)}% saved)" if baseline > returned else ""
            out.append(f"Usage: {calls} calls returned ~{returned:,} tokens; reading the same files whole "
                       f"would be ~{baseline:,}{saved}. Estimates at ~4 characters per token.")
        return "\n".join(out)
