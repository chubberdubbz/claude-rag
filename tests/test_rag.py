"""Run with:  python -m unittest discover tests"""
import os
import shutil
import sys
import tempfile
import time
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag import Retriever, estimate, format_hits, trim_history  # noqa: E402
from rag.chunker import chunk, read_lines, redact, symbols  # noqa: E402

LUA = """local Shop = {}

function Shop.buyPolish(player, colorName)
    local price = Shop.prices[colorName]
    if player.coins < price then
        return false, "not enough coins"
    end
    player.coins = player.coins - price
    return true
end

local function startRound(seconds)
    roundTimer = seconds
    while roundTimer > 0 do
        task.wait(1)
        roundTimer = roundTimer - 1
    end
end

function Shop.refund(player, colorName)
    player.coins = player.coins + Shop.prices[colorName]
end

return Shop
"""

BIG_PY = "def big():\n" + "".join(f"    x{i} = {i}  # filler line number {i}\n" for i in range(200)) + \
         "\ndef tail():\n    return 'zebra crossing'\n"


class FakeEmbedder:
    """Deterministic bag-of-words vectors, so the semantic path runs without a model."""
    model, enabled, error = "fake", True, None
    ready = True

    def load(self):
        return True

    def warm(self):
        pass

    def embed(self, texts):
        import numpy as np

        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, zlib.crc32(w.encode()) % 64] += 1
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        norm[norm == 0] = 1
        return out / norm


class Base(unittest.TestCase):
    embeddings = "off"
    use_fts = True

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = os.path.join(self.tmp, "game")
        os.makedirs(os.path.join(self.src, "node_modules"))
        self.write("shop.lua", LUA)
        self.write("big.py", BIG_PY)
        self.write("README.md", "# Nail game\n\nIntro text.\n\n## Monetization\n\nGame passes and coins.\n")
        self.write("node_modules/junk.js", "function buyPolish() {}\n")
        self.write(".env", "API_KEY=abc\n")
        self.write("secret-keys.json", '{"k": 1}\n')
        self.rag = self.make()

    def tearDown(self):
        self.rag.store.db.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, rel, text):
        path = os.path.join(self.src, rel)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def make(self, embedder=None):
        cfg = {"folders": [self.src], "index_dir": os.path.join(self.tmp, "index"),
               "notes_dir": os.path.join(self.tmp, "notes"), "embeddings": self.embeddings,
               "refresh_seconds": 0}
        return Retriever(cfg, embedder=embedder, use_fts=self.use_fts)


class ChunkerTests(unittest.TestCase):
    def test_text_matches_line_ranges(self):
        for src, ext in ((LUA, ".lua"), (BIG_PY, ".py")):
            lines = src.splitlines()
            parts = chunk(lines, ext, chunk_lines=12, overlap=3, chunk_chars=600)
            self.assertTrue(parts)
            for p in parts:
                self.assertEqual(p["text"], "\n".join(lines[p["lo"] - 1 : p["hi"]]))
            covered = set()
            for p in parts:
                covered.update(range(p["lo"], p["hi"] + 1))
            missing = [i for i in range(1, len(lines) + 1) if i not in covered and lines[i - 1].strip()]
            self.assertEqual(missing, [])

    def test_functions_start_chunks(self):
        lines = LUA.splitlines()
        parts = chunk(lines, ".lua", chunk_lines=10, overlap=2, chunk_chars=2400)
        starts = {p["lo"] for p in parts}
        self.assertIn(3, starts)   # function Shop.buyPolish
        self.assertIn(12, starts)  # local function startRound
        self.assertEqual([n for _, _, n in symbols(lines, ".lua")], ["Shop.buyPolish", "startRound", "Shop.refund"])

    def test_js_and_md_symbols(self):
        js = ["const tg = (m, body) => fetch(m)", "async function brain(desk) {", "  const x = 1", "}", "class Bot {}"]
        self.assertEqual([n for _, _, n in symbols(js, ".js")], ["tg", "brain", "Bot"])
        self.assertEqual([n for _, _, n in symbols(["# A", "text", "## B"], ".md")], ["A", "B"])

    def test_huge_line_is_clipped(self):
        parts = chunk(["x" * 50000, "short"], ".json")
        self.assertLess(sum(len(p["text"]) for p in parts), 5000)

    def test_redact(self):
        self.assertNotIn("sk-ant-api03", redact("key = 'sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAA'"))
        self.assertEqual(redact("nothing secret here"), "nothing secret here")


class KeywordTests(Base):
    def test_finds_function_and_respects_budget(self):
        hits = self.rag.search("buy polish coins", max_tokens=300)
        self.assertEqual(hits[0]["path"], "game/shop.lua")
        self.assertIn("buyPolish", hits[0]["text"])
        self.assertLessEqual(estimate(format_hits(hits)), 300)
        for budget in (120, 250, 600, 2000):
            for q in ("filler line number", "coins", "polish round shop game"):
                self.assertLessEqual(estimate(self.rag.context(q, max_tokens=budget)), budget, (q, budget))

    def test_camel_case_split(self):
        self.assertIn("startRound", self.rag.search("start round timer")[0]["text"])

    def test_ignored_and_secret_files_never_indexed(self):
        paths = {r[0] for r in self.rag.store.file_rows()} if self.rag.refresh(force=True) else set()
        self.assertEqual(paths, {"game/shop.lua", "game/big.py", "game/README.md"})
        for bad in ("game/.env", "game/secret-keys.json", "game/node_modules/junk.js",
                    os.path.join(self.tmp, "index", "rag.db"), "/etc/passwd", "game/../index/rag.db"):
            with self.assertRaises(ValueError):
                self.rag.get_lines(bad)

    def test_incremental_update_and_delete(self):
        self.assertEqual(format_hits(self.rag.search("flamingo")), "No matches.")
        path = self.write("new.lua", "local function flamingoDance()\n  return 1\nend\n")
        self.assertEqual(self.rag.search("flamingo")[0]["path"], "game/new.lua")
        time.sleep(0.01)
        self.write("new.lua", "local function pelicanDance()\n  return 22\nend\n")
        self.assertEqual(format_hits(self.rag.search("flamingo")), "No matches.")
        self.assertEqual(self.rag.search("pelican")[0]["path"], "game/new.lua")
        os.remove(path)
        self.assertEqual(format_hits(self.rag.search("pelican")), "No matches.")

    def test_big_function_is_truncated_with_pointer(self):
        hits = self.rag.search("filler line number", k=3, max_tokens=200)
        self.assertTrue(hits[0]["truncated"])
        self.assertLess(hits[0]["end"], hits[0]["full_end"])
        self.assertIn("continues to line", format_hits(hits))

    def test_weak_matches_become_pointers(self):
        hits = self.rag.search("buy polish coins price", max_tokens=2000)
        self.assertIn("buyPolish", hits[0]["text"])
        readme = [h for h in hits if h["path"] == "game/README.md"]
        self.assertTrue(readme and readme[0]["text"] == "")
        self.assertIn("Also relevant", format_hits(hits))

    def test_budget_holds_with_long_paths(self):
        deep = os.path.join(self.src, "a_rather_long_folder_name", "another_long_folder_name")
        os.makedirs(deep)
        for i in range(6):
            self.write(f"a_rather_long_folder_name/another_long_folder_name/module_number_{i}.lua",
                       f"local function paintRoller{i}()\n" + "  -- paint roller filler\n" * 60 + "end\n")
        for budget in (150, 250, 400):
            self.assertLessEqual(estimate(self.rag.context("paint roller filler", max_tokens=budget)), budget)

    def test_cut_excerpt_starts_at_best_match(self):
        hits = self.rag.search("zebra crossing filler line number", k=3, max_tokens=120)
        self.assertIn("zebra", hits[0]["text"])

    def test_neighbouring_chunks_merge(self):
        hits = self.rag.search("filler line number", k=5, max_tokens=100000)
        big = [h for h in hits if h["path"] == "game/big.py"]
        self.assertEqual(len(big), 1)
        lines = BIG_PY.splitlines()
        self.assertEqual(big[0]["text"], "\n".join(lines[big[0]["start"] - 1 : big[0]["end"]]))

    def test_path_filter(self):
        hits = self.rag.search("coins", path="README")
        self.assertTrue(hits and all(h["path"] == "game/README.md" for h in hits))

    def test_file_tools(self):
        out = self.rag.get_lines("game/shop.lua", 3, 5)
        self.assertTrue(out.startswith("game/shop.lua:3-5 of"))
        self.assertIn("3: function Shop.buyPolish", out)
        self.assertEqual(self.rag.get_lines("shop.lua", 1, 1).splitlines()[1], "1: local Shop = {}")
        self.assertEqual(self.rag.get_lines(os.path.join(self.src, "shop.lua"), 1, 1).splitlines()[0],
                         "game/shop.lua:1-1 of 24")
        self.assertIn("12: startRound", self.rag.outline("game/shop.lua"))
        self.assertIn("game/shop.lua:12:", self.rag.grep("startround"))
        self.assertEqual(self.rag.grep("no_such_thing_anywhere"), "No matches.")
        self.assertIn("game/big.py", self.rag.grep("big(", path="big"))  # bad regex -> literal

    def test_notes_and_stats(self):
        self.rag.save_note("Shop rework", "Decided to add a rainbow polish bundle next.")
        self.assertEqual(self.rag.search("rainbow bundle")[0]["path"].split("/")[0], "notes")
        self.rag.search("filler line number", max_tokens=200)
        self.assertIn("% saved", self.rag.stats())

    def test_survives_reopen(self):
        self.rag.search("coins")
        self.rag.store.db.close()
        self.rag = self.make()
        self.assertEqual(self.rag.refresh(force=True)["indexed"], 0)
        self.assertEqual(self.rag.search("refund")[0]["path"], "game/shop.lua")


class NoFtsTests(KeywordTests):
    use_fts = False


class SemanticTests(Base):
    embeddings = "auto"

    def make(self, embedder=None):
        return super().make(FakeEmbedder())

    def test_vectors_are_written_and_used(self):
        r = self.rag.refresh(force=True, wait=True)
        self.assertEqual(r["embedded"], r["chunks"])
        hits = self.rag.search("player coins price refund")
        self.assertEqual(hits[0]["path"], "game/shop.lua")
        self.assertIsNotNone(hits[0]["sim"])
        self.assertIn("on (", self.rag.stats())

    def test_background_fill(self):
        self.rag.refresh(force=True)
        self.write("late.lua", "local function wombatParade()\n  return 3\nend\n")
        self.rag.search("wombat")
        for _ in range(100):
            if not self.rag.store.count_missing():
                break
            time.sleep(0.05)
        self.assertEqual(self.rag.store.count_missing(), 0)


class HandoffTests(Base):
    def test_inbox_newest_first_and_archive(self):
        notes = os.path.join(self.tmp, "notes")
        os.makedirs(notes)
        for i, (name, title) in enumerate([("2026-11-14-handoff-old-city.md", "HANDOFF: old city fix"),
                                           ("2026-11-18-handoff-new-ui.md", "HANDOFF: new UI theme"),
                                           ("2026-11-18-nail-game-notes.md", "Nail game notes")]):
            path = os.path.join(notes, name)
            with open(path, "w") as f:
                f.write(f"# {title}\n\nFirst sentence about {name}. More text here.\n")
            os.utime(path, (1_700_000_000 + i * 100, 1_700_000_000 + i * 100))
        out = self.rag.handoffs()
        self.assertIn("2 unread", out)
        self.assertLess(out.index("new-ui"), out.index("old-city"))   # newest first
        self.assertNotIn("nail-game-notes", out)                      # not a handoff
        self.assertIn("First sentence about 2026-11-18-handoff-new-ui.md.", out)
        # grep shows newest files first too
        self.assertTrue(self.rag.grep("HANDOFF", path="notes").startswith("notes/2026-11-18-handoff-new-ui.md"))
        self.assertIn("matched 2", self.rag.handoff_done("handoff"))  # ambiguous part
        self.assertIn("Archived 1; 1 unread left.", self.rag.handoff_done("old-city"))
        self.assertTrue(os.path.exists(os.path.join(notes, "archive", "2026-11-14-handoff-old-city.md")))
        # archived note is still searchable, but a current file outranks it
        self.assertEqual(self.rag.search("old city fix")[0]["path"], "notes/archive/2026-11-14-handoff-old-city.md")
        self.write("city.md", "# Old city fix\n\nThe old city fix moved to the new road pack.\n")
        self.assertEqual(self.rag.search("old city fix")[0]["path"], "game/city.md")
        self.assertIn("Archived 1; 0 unread left.", self.rag.handoff_done("all"))
        self.assertEqual(self.rag.handoffs(), "No unread handoffs.")

    def test_long_note_warns(self):
        self.assertIn("long", self.rag.save_note("HANDOFF: big", "word " * 600))
        self.assertNotIn("long", self.rag.save_note("HANDOFF: small", "Installed v3 in Studio."))


class RobloxSyncTests(Base):
    XML = """<roblox version="4"><Item class="Folder" referent="R1"><Properties><string name="Name">ZZSrcAll</string></Properties>
<Item class="ModuleScript" referent="R2"><Properties><string name="Name">ReplicatedStorage.Shop.Prices</string>
<ProtectedString name="Source"><![CDATA[local P = {}
P.%s = 5
return P]]></ProtectedString></Properties></Item></Item></roblox>"""

    def test_export_is_extracted_and_reextracted_on_change(self):
        export = os.path.join(self.tmp, "ZZSrcAll.rbxmx")
        dest = os.path.join(self.src, "rbx")
        with open(export, "w") as f:
            f.write(self.XML % "flamingoPolish")
        self.rag.cfg["roblox_exports"] = [{"file": export, "dest": dest}]
        hits = self.rag.search("flamingo polish")
        self.assertEqual(hits[0]["path"], "game/rbx/ReplicatedStorage/Shop/Prices.lua")
        self.assertEqual(self.rag.get_lines(hits[0]["path"], 2, 2).splitlines()[1], "2: P.flamingoPolish = 5")
        time.sleep(0.02)
        with open(export, "w") as f:
            f.write(self.XML % "pelicanPolish")
        self.assertEqual(self.rag.search("flamingo"), [])
        self.assertEqual(self.rag.search("pelican polish")[0]["path"], "game/rbx/ReplicatedStorage/Shop/Prices.lua")

    def test_bad_export_reports_error_without_breaking(self):
        export = os.path.join(self.tmp, "broken.rbxmx")
        with open(export, "w") as f:
            f.write("<roblox><Item")
        self.rag.cfg["roblox_exports"] = [{"file": export, "dest": os.path.join(self.src, "rbx")}]
        r = self.rag.refresh(force=True)
        self.assertTrue(any("roblox export" in e for e in r["errors"]))
        self.assertEqual(self.rag.search("refund")[0]["path"], "game/shop.lua")


class ConfigReloadTests(unittest.TestCase):
    def test_new_folder_in_config_is_picked_up(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("pyyaml not installed")
        tmp = tempfile.mkdtemp()
        try:
            for name, word in (("a", "armadillo"), ("b", "barracuda")):
                os.makedirs(os.path.join(tmp, name))
                with open(os.path.join(tmp, name, "x.md"), "w") as f:
                    f.write(f"# {word}\n")
            cfg = os.path.join(tmp, "config.yaml")
            body = "index_dir: index\nnotes_dir: notes\nembeddings: off\nrefresh_seconds: 3600\nfolders:\n  - %s\n"
            with open(cfg, "w") as f:
                f.write(body % os.path.join(tmp, "a"))
            rag = Retriever(cfg)
            self.assertEqual(rag.search("armadillo")[0]["path"], "a/x.md")
            self.assertEqual(rag.search("barracuda"), [])
            time.sleep(0.02)
            with open(cfg, "w") as f:
                f.write(body % os.path.join(tmp, "b"))
            self.assertEqual(rag.search("barracuda")[0]["path"], "b/x.md")
            self.assertEqual(rag.search("armadillo"), [])
            rag.store.db.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class HistoryTests(unittest.TestCase):
    def test_trim_history(self):
        msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": "word " * 200} for i in range(10)]
        kept, dropped = trim_history(msgs, max_tokens=600)
        self.assertEqual(kept + [], msgs[len(dropped):])
        self.assertEqual(kept[0]["role"], "user")
        self.assertTrue(0 < len(kept) < 10)
        self.assertEqual(trim_history(msgs[:1], 1)[0], msgs[:1])


class DocxTests(unittest.TestCase):
    def test_docx_tables_and_paragraphs(self):
        try:
            import docx
        except ImportError:
            self.skipTest("python-docx not installed")
        tmp = tempfile.mkdtemp()
        try:
            d = docx.Document()
            d.add_paragraph("Scope of work")
            t = d.add_table(rows=1, cols=2)
            t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Exterior", "$4,200"
            d.add_paragraph("Payment terms")
            path = os.path.join(tmp, "q.docx")
            d.save(path)
            self.assertEqual(read_lines(path), ["Scope of work", "Exterior | $4,200", "Payment terms"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
