"""Validate vault notes against the rules in CLAUDE.md.

Checks: line count, balanced code fences, no ASCII box art, wikilinks that resolve,
embedded assets (SVG/PNG/JPG) that exist, and Mermaid diagrams that use the vault theme line.

Usage: python scripts/check_note.py "path/to/note.md" [more notes...]
Links are checked against full vault paths under SW-ML-AI Engineering/ (or the note's own folder).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "SW-ML-AI Engineering"
LINK = re.compile(r"\[\[([^\]|#\\]+)")
BOX = re.compile("[┌└│├─]")
MERMAID = re.compile(r"```mermaid\n(.*?)```", re.S)
ASSET_EXT = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")

for f in sys.argv[1:]:
    p = Path(f)
    text = p.read_text(encoding="utf-8")
    body = re.sub(r"```.*?```", "", text, flags=re.S)
    body = re.sub(r"~~~.*?~~~", "", body, flags=re.S)
    broken, missing_assets = [], []
    for m in LINK.finditer(body):
        target = m.group(1).strip()
        if target.lower().endswith(ASSET_EXT):
            if not (ROOT / target).exists() and not (p.parent / target).exists():
                missing_assets.append(target)
        elif not (ROOT / (target + ".md")).exists() and not (p.parent / (target + ".md")).exists():
            broken.append(target)
    diagrams = MERMAID.findall(text)
    unthemed = sum(1 for d in diagrams if not d.lstrip().startswith("%%{init:"))
    print(p.name[:50], "| lines:", len(text.splitlines()), "| fences even:", text.count("```") % 2 == 0,
          "| ascii:", bool(BOX.search(text)), "| mermaid unthemed:", f"{unthemed}/{len(diagrams)}",
          "| broken:", broken, "| missing assets:", missing_assets)
