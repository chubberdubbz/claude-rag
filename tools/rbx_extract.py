"""Extract every script from a Roblox .rbxmx/.rbxlx export into .lua files (one per script).

  python tools/rbx_extract.py <file.rbxmx> <output folder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.roblox import extract  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    r = extract(sys.argv[1], sys.argv[2])
    print(f"{r['scripts']} scripts, {r['lines']} lines written to {sys.argv[2]} "
          f"(dump saved {r['saved']}; {r['removed']} stale files removed)")
