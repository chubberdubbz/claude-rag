"""Extract every script from a Roblox XML file (.rbxmx model or .rbxlx place) into .lua files,
so they can be indexed and searched instead of read whole.

  python tools/rbx_extract.py <file.rbxmx> <output folder>

Each file holds the script's exact source, so line numbers match Studio.
Script -> name.server.lua, LocalScript -> name.client.lua, ModuleScript -> name.lua.
Files written by an earlier run that are no longer in the dump are removed (or emptied).
"""
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

SUFFIX = {"Script": ".server.lua", "LocalScript": ".client.lua", "ModuleScript": ".lua"}
SERVICES = {
    "Workspace", "ReplicatedFirst", "ReplicatedStorage", "ServerScriptService", "ServerStorage",
    "StarterGui", "StarterPack", "StarterPlayer", "Lighting", "SoundService", "Players", "Teams", "Chat",
}


def clean(segment: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", segment).strip(" .") or "_"


def walk(item, trail, found):
    name, source = item.get("class"), None
    props = item.find("Properties")
    if props is not None:
        for prop in props:
            if prop.get("name") == "Name":
                name = prop.text or name
            elif prop.get("name") == "Source":
                source = prop.text or ""
    here = trail + [name]
    if item.get("class") in SUFFIX and source is not None:
        found.append((here, item.get("class"), source))
    for child in item.findall("Item"):
        walk(child, here, found)


def extract(src: str, dest: str) -> dict:
    tops = ET.parse(src).getroot().findall("Item")
    found = []
    for top in tops:
        walk(top, [], found)
    wrapped = len(tops) == 1 and tops[0].get("class") in ("Folder", "Model")  # drop the container's name
    files = {}
    for trail, cls, source in found:
        parts = trail[1:] if wrapped and len(trail) > 1 else trail
        if len(parts) == 1 and parts[0].split(".")[0] in SERVICES:  # "ReplicatedStorage.Shop.Prices"
            parts = parts[0].split(".")
        rel = "/".join(clean(p) for p in parts)
        path, i = rel + SUFFIX[cls], 2
        while path.lower() in files:
            path, i = f"{rel}~{i}{SUFFIX[cls]}", i + 1
        files[path.lower()] = (path, source)

    os.makedirs(dest, exist_ok=True)
    manifest = os.path.join(dest, ".rbx_manifest")
    try:
        with open(manifest, encoding="utf-8") as f:
            previous = json.load(f)["files"]
    except (OSError, ValueError, KeyError):
        previous = []
    lines = 0
    for path, source in files.values():
        full = os.path.join(dest, *path.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(source)
        lines += source.count("\n") + 1
    current = [path for path, _ in files.values()]
    stale = [p for p in previous if p.lower() not in files]
    for path in stale:
        full = os.path.join(dest, *path.split("/"))
        try:
            os.remove(full)
        except OSError:
            try:
                open(full, "w").close()  # cannot delete here: leave it empty so nothing stale is indexed
            except OSError:
                pass
    saved = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(os.path.getmtime(src)))
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump({"source": os.path.basename(src), "saved": saved, "files": current}, f, indent=1)
    with open(os.path.join(dest, "_SNAPSHOT.md"), "w", encoding="utf-8") as f:
        f.write(
            f"# Roblox source snapshot\n\nExtracted from `{os.path.basename(src)}`, saved {saved}: "
            f"{len(current)} scripts, {lines} lines.\n\nAnything changed in Studio after that time is NOT in "
            "these files. Export the scripts again and re-run the extractor to refresh.\n"
        )
    return {"scripts": len(current), "lines": lines, "removed": len(stale), "saved": saved}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    r = extract(sys.argv[1], sys.argv[2])
    print(f"{r['scripts']} scripts, {r['lines']} lines written to {sys.argv[2]} "
          f"(dump saved {r['saved']}; {r['removed']} stale files removed)")
