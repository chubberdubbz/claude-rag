"""Configuration: defaults merged with config.yaml (or a dict)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "folders": [],
    "extensions": [
        ".py", ".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx", ".lua", ".luau", ".html", ".css",
        ".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".ps1", ".bat", ".docx", ".csv",
        ".cs", ".cpp", ".h", ".sql", ".sh",
    ],
    "ignore_dirs": ["node_modules", ".git", "__pycache__", "dist", "build", ".venv", "venv", "index"],
    # File names that are never indexed or readable (lock files, bundles, likely secrets).
    "ignore_files": [
        "package-lock.json", "yarn.lock", "*.min.js", "*.min.css", "*.map",
        ".env*", "*.pem", "*.key", "id_rsa*", "*secret*", "*credential*",
    ],
    "max_file_mb": 2,
    "chunk_lines": 50,
    "overlap_lines": 8,
    "chunk_chars": 2400,
    "embeddings": "auto",  # auto | off  (off = keyword search only, no model needed)
    "embed_model": "BAAI/bge-small-en-v1.5",
    "embed_cache_dir": None,
    "refresh_seconds": 30,  # how often a search re-checks the folders for changed files
    "default_max_tokens": 1200,
    # Roblox exports to re-extract automatically when they change: [{file: ..., dest: ...}]
    "roblox_exports": [],
    "index_dir": "index",
    "notes_dir": "notes",
}


def load(source=None) -> dict:
    """source: None (config.yaml next to the code), a path, or a dict of overrides."""
    cfg = dict(DEFAULTS)
    base = ROOT
    if isinstance(source, dict):
        cfg.update({k: v for k, v in source.items() if v is not None})
    else:
        path = Path(source or os.environ.get("CLAUDE_RAG_CONFIG") or ROOT / "config.yaml")
        if path.exists():
            import yaml

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            cfg.update({k: v for k, v in data.items() if v is not None})
            base = path.resolve().parent
    for key in ("index_dir", "notes_dir"):
        d = Path(str(cfg[key])).expanduser()
        cfg[key] = d if d.is_absolute() else base / d
    cfg["folders"] = [str(f) for f in (cfg["folders"] or [])]
    cfg["extensions"] = {str(e).lower() for e in cfg["extensions"]}
    cfg["ignore_dirs"] = set(cfg["ignore_dirs"])
    cfg["ignore_files"] = [str(p).lower() for p in cfg["ignore_files"]]
    return cfg
