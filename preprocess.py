"""Vault ingestion: load, clean, and filter Obsidian markdown notes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


MIN_WORD_COUNT = 50   # notes shorter than this are too sparse to embed meaningfully


@dataclass
class Note:
    note_id: str        # vault-relative path without extension, e.g. "30-knowledge/ml/attention"
    path: Path
    title: str
    text: str           # cleaned prose, ready for embedding
    word_count: int


def _strip_frontmatter(raw: str) -> str:
    """Remove YAML frontmatter block at the top of the file."""
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end != -1:
            return raw[end + 4:]
    return raw


_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`]+`")
_WIKILINK = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")   # keep display text
_MD_LINK = re.compile(r"!\[.*?\]\(.*?\)")                    # image links → drop
_URL_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")             # [text](url) → keep text
_HEADERS = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_BOLD_ITALIC = re.compile(r"\*{1,3}([^*]+)\*{1,3}")
_STRIKETHROUGH = re.compile(r"~~([^~]+)~~")
_TABLE_ROW = re.compile(r"^\|.*\|$", re.MULTILINE)
_TABLE_SEP = re.compile(r"^\|[-| :]+\|$", re.MULTILINE)
_HORIZONTAL_RULE = re.compile(r"^[-*_]{3,}$", re.MULTILINE)
_TAGS = re.compile(r"#\w[\w/]*")
_WHITESPACE = re.compile(r"\n{3,}")


def _clean(raw: str) -> str:
    text = _strip_frontmatter(raw)

    # Large code blocks: keep only the text before and after, not the code itself.
    # This preserves surrounding prose context for embedding.
    text = _CODE_FENCE.sub(" ", text)
    text = _INLINE_CODE.sub(" ", text)

    text = _MD_LINK.sub("", text)
    text = _WIKILINK.sub(r"\1", text)       # [[Page|Label]] → Label; [[Page]] → Page
    text = _URL_LINK.sub(r"\1", text)
    text = _HEADERS.sub("", text)
    text = _BOLD_ITALIC.sub(r"\1", text)
    text = _STRIKETHROUGH.sub(r"\1", text)
    text = _TABLE_ROW.sub("", text)
    text = _TABLE_SEP.sub("", text)
    text = _HORIZONTAL_RULE.sub("", text)
    text = _TAGS.sub("", text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE.sub("\n\n", text)
    text = " ".join(text.split())
    return text.strip()


def _should_skip(vault_root: Path, path: Path) -> bool:
    rel = path.relative_to(vault_root)
    parts = rel.parts
    if any(p.startswith("_templates") for p in parts):
        return True
    # MOCs (maps of content) are structural index pages, not knowledge
    if "MOC" in path.stem or path.stem.startswith("_"):
        return True
    if any(p in ("Excalidraw", "_assets", "_scripts", ".obsidian", ".trash") for p in parts):
        return True
    return False


def load_vault(vault_path: str | Path, min_words: int = MIN_WORD_COUNT) -> list[Note]:
    """Return cleaned Note objects for all qualifying notes in the vault."""
    vault_root = Path(vault_path).expanduser().resolve()
    notes: list[Note] = []

    for md_path in sorted(vault_root.rglob("*.md")):
        if _should_skip(vault_root, md_path):
            continue

        raw = md_path.read_text(encoding="utf-8", errors="ignore")
        text = _clean(raw)
        words = text.split()

        if len(words) < min_words:
            continue

        rel = md_path.relative_to(vault_root)
        note_id = str(rel.with_suffix(""))

        notes.append(Note(
            note_id=note_id,
            path=md_path,
            title=md_path.stem.replace("-", " ").replace("_", " "),
            text=text,
            word_count=len(words),
        ))

    return notes


if __name__ == "__main__":
    import os
    vault = os.environ.get("OBSIDIAN_VAULT", ".")
    notes = load_vault(vault)
    print(f"Loaded {len(notes)} notes")
    for n in notes[:5]:
        print(f"  {n.note_id}  ({n.word_count} words)")
