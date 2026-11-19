# claude-rag

A small local search index that lets Claude (or your own bot) read **the few lines that matter instead of whole files**. A 2,000-line script costs roughly 25,000 tokens to read; the three excerpts that answer the question cost about 1,000.

Everything runs on your own machine. Nothing is uploaded, and no API calls are made to build or search the index.

## What it does

- **Hybrid search** – keyword ranking (SQLite FTS5) fused with meaning-based ranking (a small local embedding model). Exact names like `buyPolish` and loose questions like "how does the shop take coins" both work. If the embedding model isn't installed or hasn't loaded yet, search still works on keywords alone.
- **Chunks follow the code** – files are split at function, class and heading boundaries (Lua/Luau, Python, JavaScript/TypeScript, Markdown), so an excerpt is a whole function, not a random 50-line window. Word documents (`.docx`, including tables) are indexed too.
- **Hard token cap** – every search takes `max_tokens`. Strong matches are returned in full, the last one that fits is cut at a line boundary, and weak matches or anything past the budget become one-line pointers (`path:start-end`) to fetch only if needed.
- **Always fresh** – searches re-check the folders for changed files every 30 seconds. No watcher process to keep running.
- **Short paths** – results use `Folder/sub/file.lua:12-40` instead of long absolute paths, and every tool accepts those short paths back.
- **Safe by default** – tools can only read files inside the folders you list; `.env`, key files and lock files are skipped; strings that look like API keys are blanked before they are stored or returned.
- **Measures itself** – `stats` reports how many tokens were returned versus what reading the same files whole would have cost.

## Tools (MCP)

| Tool | Use it for |
| --- | --- |
| `search(query, k=5, max_tokens=1200, path="")` | Find the relevant excerpts. Start here. |
| `get_lines(path, start, end)` | Read an exact line range (60 lines by default, 200 max). |
| `outline(path)` | A file's functions/headings with line numbers, plus its size. |
| `grep(pattern, path="")` | Exact or regex match, returns `path:line: text`. |
| `save_note(title, text)` | Save a short summary of a chat so the next one can find it. Title it `HANDOFF: …` for work another chat must pick up. |
| `handoffs(limit=20)` | Unread handoffs from other chats, newest first, one line each. |
| `handoff_done(names)` | Archive handoffs that have been dealt with (`'all'` or file names). |
| `reindex(full=False)` | Force a re-scan now. |
| `stats()` | Index size and tokens saved so far. |

## Install

Requires Python 3.10+ from [python.org](https://www.python.org/downloads/) (the Microsoft Store Python cannot be launched by the Claude desktop app).

**Windows:** double-click `setup.bat`. It installs the packages, creates `config.yaml`, builds the index and registers the server with the Claude desktop app. Then fully quit Claude (tray icon → Quit) and reopen it.

**Manual (any OS):**

```
pip install -r requirements.txt
cp config.example.yaml config.yaml     # then list your folders in it
python ingest.py                       # build the index
python register.py                     # add the server to Claude desktop's config
```

Keyword-only mode needs just `pyyaml` (and `mcp` for the Claude integration): set `embeddings: off` in `config.yaml` and skip the rest.

## Command line

```
python ingest.py                     update the index
python ingest.py --full              rebuild from scratch
python ingest.py search "question"   try a search
python ingest.py stats               index size and tokens saved
python -m unittest discover tests    run the tests
```

## Use it in your own bot

**Python** – import it directly:

```python
from rag import Retriever, trim_history

rag = Retriever()                                   # reads config.yaml
block = rag.context("how do reminders get scheduled", max_tokens=800)   # text ready for a prompt
hits = rag.search("reminders", k=5, max_tokens=800)                     # or structured results
```

**Anything else (Node, etc.)** – run the local HTTP API next to your bot:

```
python server.py --http 8765
GET http://127.0.0.1:8765/context?q=...&max_tokens=800     -> {"context": "..."}
GET http://127.0.0.1:8765/search?q=...&k=5                 -> {"hits": [...], "tokens": n}
GET /lines?path=&start=&end=   /outline?path=   /grep?pattern=   /stats   /reindex
```

It listens on `127.0.0.1` only, so the index has to run on the same machine as the bot. `examples/bot_python.py` and `examples/bot_node.js` show a complete request with retrieval and prompt caching together.

## The token-saving playbook

The index is one of six habits. Each one removes a different kind of waste, so they add up.

1. **Retrieve, don't paste.** Never put a whole file, notebook or chat log in the prompt. Ask the index for excerpts under a fixed budget (`max_tokens=800` is plenty for most questions).
2. **Cache the part that never changes.** Put fixed instructions and tool definitions first and mark them with `cache_control`; cached input is billed at a fraction of the normal price. Anything that changes per message – the current time, retrieved excerpts, a notebook – goes *after* the cached block. One changing word at the top (a timestamp, for example) makes the whole prompt uncacheable. Very short prompts are below the minimum cacheable size, so this pays off once the fixed part is long.
3. **Bound the history.** Send the last few turns, not the whole conversation: `trim_history(messages, max_tokens=2000)` returns what to keep and what was dropped. Summarise the dropped part into a few lines once (`save_note`) instead of re-sending it every turn.
4. **Use the cheapest model that can do the job.** Route routine messages to a small model and escalate only when the task is hard.
5. **Cap the output and the loop.** Set `max_tokens` on replies to what the channel needs (a text message is not 3,000 tokens) and limit tool rounds.
6. **Measure.** Log the `usage` block of every API response (input, cached, output) and check `stats` here. Cut whatever is biggest.

## Configuration

`config.yaml` (copied from `config.example.yaml`; never committed):

| Key | Default | Meaning |
| --- | --- | --- |
| `folders` | – | Folders to index. The `notes/` folder is always included. |
| `extensions` | common code and text types | File types to index. |
| `ignore_dirs` / `ignore_files` | `node_modules`, `.git`, `.env*`, … | Never indexed or readable. |
| `embeddings` | `auto` | `off` = keyword search only. |
| `embed_model` | `BAAI/bge-small-en-v1.5` | Any fastembed text model. Changing it re-embeds the index. |
| `chunk_lines` / `chunk_chars` | 50 / 2400 | Maximum chunk size. |
| `refresh_seconds` | 30 | How often a search re-checks the folders. |
| `default_max_tokens` | 1200 | Budget when a search doesn't give one. |

## Handoffs between chats

Chats can't read each other, so they pass work through the notes folder:

- A chat that finishes something another chat must act on calls `save_note` with a title starting `HANDOFF:` (under ~250 words: what changed, where it is, what to do).
- The receiving chat calls `handoffs` to see only the unread ones, newest first, reads any it needs with `get_lines`, and calls `handoff_done` when they are dealt with.
- Done handoffs move to `notes/archive/`. They stay searchable but rank below current files, so stale instructions don't crowd out new ones.

## Roblox projects

Roblox scripts live inside the place file, not on disk, so there is nothing to index until they are exported:

1. Paste `tools/roblox_dump_all.lua` into the Studio command bar. It copies every script into `ServerStorage.ZZSrcAll` (the game itself is not changed).
2. Right-click `ZZSrcAll` → **Save to File…** and save it as an `.rbxmx` file.
3. `python tools/rbx_extract.py <that file> <a folder listed in config.yaml>` writes one `.lua` file per script, with the exact source so line numbers match Studio.

Repeat after a work session to refresh; a `_SNAPSHOT.md` in the output folder records which export the files came from.

To skip step 3, list the export in `config.yaml` and the index re-extracts it whenever the file changes:

```yaml
roblox_exports:
  - file: C:\Users\you\Downloads\ZZSrcAll.rbxmx
    dest: C:\Users\you\Documents\Roblox\MyGame\src     # must be inside a folder listed under `folders`
```

Edits to `config.yaml` are picked up on the next search - no restart needed.

## What stays private

`.gitignore` keeps `config.yaml`, `index/`, `notes/` and all logs out of the repository, so your file contents, folder paths and chat notes never leave your machine. The index is a single file, `index/rag.db`; delete it to start over.

## Layout

```
rag/            the library: config, chunker, store (SQLite), embed, retriever, tokens, roblox
server.py       MCP server (stdio) and --http mode
ingest.py       command line
register.py     adds the server to the Claude desktop config
install.py      one-time setup, run by setup.bat
examples/       minimal bots (Python, Node)
tools/          Roblox export helpers (dump script, .rbxmx -> .lua extractor)
tests/          unit tests
```
