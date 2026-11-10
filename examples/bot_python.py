"""Minimal chat bot showing three savings together:
  1. retrieve a few excerpts instead of pasting files
  2. cache the part of the prompt that never changes
  3. keep the history inside a budget

  pip install anthropic
  set ANTHROPIC_API_KEY=...        (export on macOS/Linux)
  python examples/bot_python.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import anthropic  # noqa: E402

from rag import Retriever, trim_history  # noqa: E402

MODEL = os.environ.get("BOT_MODEL", "claude-haiku-5-5")
RULES = "You are a helpful assistant. (Your long, fixed instructions go here - keep them identical on every call.)"

rag = Retriever()
client = anthropic.Anthropic()
history = []

while True:
    question = input("> ").strip()
    if not question:
        break
    excerpts = rag.context(question, max_tokens=800)
    history.append({"role": "user", "content": question})
    history, dropped = trim_history(history, max_tokens=2000)  # summarise `dropped` once if it matters
    reply = client.messages.create(
        model=MODEL,
        max_tokens=600,
        system=[
            # identical on every call -> cached once the prompt is long enough
            {"type": "text", "text": RULES, "cache_control": {"type": "ephemeral"}},
            # changes every call -> must come after the cached block
            {"type": "text", "text": "Relevant excerpts from the user's files:\n" + excerpts},
        ],
        messages=history,
    )
    text = "".join(block.text for block in reply.content if block.type == "text")
    history.append({"role": "assistant", "content": text})
    print(text)
    u = reply.usage
    print(f"[input {u.input_tokens} | cached {getattr(u, 'cache_read_input_tokens', 0) or 0} | output {u.output_tokens}]")
