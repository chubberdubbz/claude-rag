"""SQLite store: files, chunks (+ optional vectors), full-text index, usage log. One file, no server."""
from __future__ import annotations

import math
import re
import sqlite3
import threading
import time

SCHEMA = "2"
_WORD = re.compile(r"[a-z0-9]+")


class Store:
    def __init__(self, path, use_fts: bool = True):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        d = self.db
        try:
            d.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            pass
        d.execute("CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT)")
        d.execute("CREATE TABLE IF NOT EXISTS usage(ts REAL, tool TEXT, returned INTEGER, baseline INTEGER)")
        if self.get("schema") != SCHEMA:
            for table in ("fts", "chunks", "files"):
                d.execute(f"DROP TABLE IF EXISTS {table}")
            self.set("schema", SCHEMA)
        d.execute(
            "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, abs TEXT, sig TEXT, tokens INTEGER, lines INTEGER)"
        )
        d.execute(
            "CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT, lo INTEGER, "
            "hi INTEGER, symbol TEXT, text TEXT, vec BLOB)"
        )
        d.execute("CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path)")
        self.fts = False
        if use_fts:
            try:
                d.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, path, symbol, extra)")
                self.fts = True
            except sqlite3.OperationalError:
                pass  # SQLite built without FTS5 -> pure-Python BM25 below
        d.commit()

    # ---- meta
    def get(self, key, default=None):
        with self.lock:
            row = self.db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return row[0] if row else default

    def set(self, key, value):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (key, str(value)))
            self.db.commit()

    def bump(self):
        """Mark the index as changed (invalidates in-memory caches, also in other processes)."""
        self.set("rev", int(self.get("rev", 0)) + 1)

    # ---- files and chunks
    def files(self) -> dict:
        with self.lock:
            return dict(self.db.execute("SELECT path, sig FROM files"))

    def file_rows(self, like: str = "") -> list:
        sql = "SELECT path, abs, tokens, lines FROM files" + (" WHERE path LIKE ?" if like else "") + " ORDER BY path"
        with self.lock:
            return self.db.execute(sql, (like,) if like else ()).fetchall()

    def file_rows_recent(self, like: str = "") -> list:
        """Like file_rows, newest-modified first."""
        sql = "SELECT path, abs, tokens, lines, sig FROM files" + (" WHERE path LIKE ?" if like else "")
        with self.lock:
            rows = self.db.execute(sql, (like,) if like else ()).fetchall()

        def mtime(row):
            try:
                return int(str(row[4]).split(":")[0])
            except ValueError:
                return 0

        rows.sort(key=lambda r: (-mtime(r), r[0]))
        return [r[:4] for r in rows]

    def paths_of(self, ids) -> dict:
        ids = list(ids)
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self.lock:
            return dict(self.db.execute(f"SELECT id, path FROM chunks WHERE id IN ({marks})", ids))

    def remove_file(self, path, commit=True):
        with self.lock:
            if self.fts:
                self.db.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE path=?)", (path,))
            self.db.execute("DELETE FROM chunks WHERE path=?", (path,))
            self.db.execute("DELETE FROM files WHERE path=?", (path,))
            if commit:
                self.db.commit()

    def replace_file(self, path, abs_path, sig, tokens, lines, chunks):
        with self.lock:
            self.remove_file(path, commit=False)
            for c in chunks:
                cur = self.db.execute(
                    "INSERT INTO chunks(path, lo, hi, symbol, text) VALUES(?,?,?,?,?)",
                    (path, c["lo"], c["hi"], c["symbol"], c["text"]),
                )
                if self.fts:
                    self.db.execute(
                        "INSERT INTO fts(rowid, text, path, symbol, extra) VALUES(?,?,?,?,?)",
                        (cur.lastrowid, c["text"], path, c["symbol"], c.get("extra", "")),
                    )
            self.db.execute(
                "INSERT OR REPLACE INTO files(path, abs, sig, tokens, lines) VALUES(?,?,?,?,?)",
                (path, abs_path, sig, tokens, lines),
            )
            self.db.commit()

    def clear(self):
        with self.lock:
            if self.fts:
                self.db.execute("DELETE FROM fts")
            self.db.execute("DELETE FROM chunks")
            self.db.execute("DELETE FROM files")
            self.db.commit()

    def chunks(self, ids) -> dict:
        ids = list(ids)
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self.lock:
            rows = self.db.execute(
                f"SELECT id, path, lo, hi, symbol, text FROM chunks WHERE id IN ({marks})", ids
            ).fetchall()
        return {r[0]: {"path": r[1], "lo": r[2], "hi": r[3], "symbol": r[4], "text": r[5]} for r in rows}

    def ids_like(self, like) -> list:
        with self.lock:
            return [r[0] for r in self.db.execute("SELECT id FROM chunks WHERE path LIKE ?", (like,))]

    def totals(self):
        with self.lock:
            files, tokens = self.db.execute("SELECT COUNT(*), COALESCE(SUM(tokens), 0) FROM files").fetchone()
            chunks, vecs = self.db.execute("SELECT COUNT(*), COUNT(vec) FROM chunks").fetchone()
        return files, tokens, chunks, vecs

    def tokens_of(self, paths) -> int:
        paths = list(paths)
        if not paths:
            return 0
        marks = ",".join("?" * len(paths))
        with self.lock:
            return self.db.execute(
                f"SELECT COALESCE(SUM(tokens), 0) FROM files WHERE path IN ({marks})", paths
            ).fetchone()[0]

    # ---- keyword search
    def keyword(self, tokens, limit, like: str = "") -> list:
        """[(chunk_id, score)] best first."""
        if not tokens:
            return []
        with self.lock:
            if not self.fts:
                return self._bm25(tokens, limit, like)
            match = " OR ".join(f'"{t}"*' if len(t) >= 4 else f'"{t}"' for t in tokens)
            sql = "SELECT fts.rowid, bm25(fts, 1.0, 2.0, 4.0, 1.5) AS s FROM fts"
            args = [match]
            if like:
                sql += " JOIN chunks c ON c.id = fts.rowid WHERE fts MATCH ? AND c.path LIKE ?"
                args.append(like)
            else:
                sql += " WHERE fts MATCH ?"
            args.append(limit)
            try:
                return [(r[0], -r[1]) for r in self.db.execute(sql + " ORDER BY s LIMIT ?", args)]
            except sqlite3.OperationalError:
                return []

    def _bm25(self, tokens, limit, like):
        sql = "SELECT id, path, symbol, text FROM chunks" + (" WHERE path LIKE ?" if like else "")
        docs = [
            (r[0], _WORD.findall(f"{r[1]} {r[2]} {r[3]}".lower()))
            for r in self.db.execute(sql, (like,) if like else ())
        ]
        if not docs:
            return []
        avg = sum(len(words) for _, words in docs) / len(docs) or 1
        tfs = [
            [sum(1 for w in words if (w.startswith(t) if len(t) >= 4 else w == t)) for t in tokens]
            for _, words in docs
        ]
        out = []
        for (cid, words), tf in zip(docs, tfs):
            score = 0.0
            for j, f in enumerate(tf):
                if f:
                    df = sum(1 for row in tfs if row[j])
                    idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                    score += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(words) / avg))
            if score > 0:
                out.append((cid, score))
        out.sort(key=lambda x: -x[1])
        return out[:limit]

    # ---- vectors
    def count_missing(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM chunks WHERE vec IS NULL").fetchone()[0]

    def missing(self, n) -> list:
        with self.lock:
            return self.db.execute(
                "SELECT id, path, symbol, text FROM chunks WHERE vec IS NULL LIMIT ?", (n,)
            ).fetchall()

    def set_vecs(self, pairs):
        with self.lock:
            self.db.executemany("UPDATE chunks SET vec=? WHERE id=?", [(v, i) for i, v in pairs])
            self.db.commit()

    def clear_vecs(self):
        with self.lock:
            self.db.execute("UPDATE chunks SET vec=NULL")
            self.db.commit()

    def vectors(self) -> list:
        with self.lock:
            return self.db.execute("SELECT id, vec FROM chunks WHERE vec IS NOT NULL ORDER BY id").fetchall()

    # ---- usage log
    def log(self, tool, returned, baseline):
        with self.lock:
            self.db.execute("INSERT INTO usage VALUES(?,?,?,?)", (time.time(), tool, returned, baseline))
            self.db.commit()

    def usage(self):
        with self.lock:
            return self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(returned), 0), COALESCE(SUM(baseline), 0) FROM usage"
            ).fetchone()
