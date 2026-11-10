"""Add claude-rag to the Claude desktop app's config. A .bak copy of the config is saved first."""
import glob
import json
import os
import shutil
import sys
from pathlib import Path


def candidates():
    out = []
    local, roaming = os.environ.get("LOCALAPPDATA"), os.environ.get("APPDATA")
    if local:  # current Windows builds keep it here
        out += glob.glob(os.path.join(local, "Claude-Data", "*", "claude_desktop_config.json"))
    if roaming:
        out.append(os.path.join(roaming, "Claude", "claude_desktop_config.json"))
    out.append(os.path.expanduser("~/Library/Application Support/Claude/claude_desktop_config.json"))
    out.append(os.path.expanduser("~/.config/Claude/claude_desktop_config.json"))
    return [Path(p) for p in out]


def main():
    entry = {"command": sys.executable, "args": [str(Path(__file__).resolve().parent / "server.py")]}
    found = [p for p in candidates() if p.exists()]
    if not found:
        print("Claude desktop config not found. In Claude: Settings > Developer > Edit config, and add:")
        print(json.dumps({"mcpServers": {"claude-rag": entry}}, indent=2))
        return 1
    for cfg in found:
        shutil.copy2(cfg, str(cfg) + ".bak")
        raw = cfg.read_text(encoding="utf-8").strip()
        data = json.loads(raw) if raw else {}
        data.setdefault("mcpServers", {})["claude-rag"] = entry
        cfg.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print("Registered in", cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
