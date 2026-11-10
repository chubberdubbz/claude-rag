"""Cheap token estimates and a history trimmer for bots."""
from __future__ import annotations


def estimate(text: str) -> int:
    """Rough token count (~4 characters per token). Good enough for budgeting."""
    return (len(text) + 3) // 4


def _size(message: dict) -> int:
    content = message.get("content", "")
    if isinstance(content, str):
        return estimate(content) + 4
    total = 4
    for block in content:
        if not isinstance(block, dict):
            total += estimate(str(block))
        elif block.get("type") == "image":
            total += 1500
        else:
            total += estimate(str(block.get("text") or block.get("content") or ""))
    return total


def trim_history(messages: list, max_tokens: int = 2000, keep_last: int = 2):
    """Keep the newest messages that fit in max_tokens.

    Returns (kept, dropped). Summarise `dropped` into one short note instead of
    re-sending it every turn. The kept list always starts with a user message.
    """
    kept, used = [], 0
    for m in reversed(messages):
        size = _size(m)
        if len(kept) >= keep_last and used + size > max_tokens:
            break
        kept.append(m)
        used += size
    kept.reverse()
    while kept and kept[0].get("role") != "user":
        kept.pop(0)
    return kept, messages[: len(messages) - len(kept)]
