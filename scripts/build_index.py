#!/usr/bin/env python3
"""Scan notes/*/*.md and generate lightweight metadata-only notes/manifest.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = ROOT / "notes"
MANIFEST_PATH = NOTES_DIR / "manifest.json"
CATEGORIES = ["传统算法", "LLM", "系统与工程", "基础"]

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
H3_RE = re.compile(r"^###\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*```")


def extract_h3_headings(text: str) -> list[str]:
    """Extract top-level ### section headings outside fenced code blocks."""
    body = FRONTMATTER_RE.sub("", text, count=1)
    headings: list[str] = []
    in_fence = False
    for line in body.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = H3_RE.match(line)
        if m:
            headings.append(m.group(1).strip())
    return headings


def parse_frontmatter(text: str) -> dict[str, object]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}

    meta: dict[str, object] = {}
    lines = match.group(1).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()

        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            meta[key] = [
                item.strip().strip("\"'")
                for item in inner.split(",")
                if item.strip().strip("\"'")
            ]
        elif val == "":
            items: list[str] = []
            while i < len(lines) and lines[i].lstrip().startswith("- "):
                items.append(lines[i].lstrip()[2:].strip().strip("\"'"))
                i += 1
            meta[key] = items
        else:
            meta[key] = val.strip("\"'")
    return meta


def main() -> None:
    entries: list[dict[str, object]] = []
    for md_path in sorted(NOTES_DIR.rglob("*.md")):
        rel_path = md_path.relative_to(ROOT).as_posix()
        raw_text = md_path.read_text(encoding="utf-8")
        meta = parse_frontmatter(raw_text)
        headings = extract_h3_headings(raw_text)
        folder_cat = md_path.parent.name
        category = str(meta.get("category") or folder_cat)
        date_str = str(meta.get("date") or "")
        updated_str = str(meta.get("updated") or "")
        tags = meta.get("tags") if isinstance(meta.get("tags"), list) else []

        entries.append(
            {
                "id": md_path.stem,
                "title": str(meta.get("title") or md_path.stem),
                "date": date_str,
                "updated": updated_str,
                "category": category,
                "tags": tags,
                "headings": headings,
                "path": rel_path,
            }
        )

    entries.sort(
        key=lambda x: (str(x.get("updated") or x.get("date") or ""), str(x["id"])),
        reverse=True,
    )

    payload = {
        "categories": CATEGORIES,
        "notes": entries,
    }
    MANIFEST_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Updated {MANIFEST_PATH} ({len(entries)} notes)")


if __name__ == "__main__":
    main()
