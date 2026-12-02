"""Corpus loading and normalisation.

Reads the generated Markdown corpus, parses the front matter into document-level
metadata, and normalises whitespace so that chunk boundaries are stable across
operating systems (Windows CRLF vs macOS/Linux LF).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from ..logging_utils import get_logger

log = get_logger("ingest.loader")

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class LoadedDocument:
    doc_id: str
    title: str
    doc_type: str
    regulation_family: str
    jurisdiction: str
    doc_version: str
    body: str
    source_path: str
    extra: Dict[str, Any] = field(default_factory=dict)


def _normalise(text: str) -> str:
    """Normalise line endings and trailing whitespace (cross-platform stability)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def parse_front_matter(text: str) -> tuple[Dict[str, str], str]:
    """Split ``---`` front matter from the body."""
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    meta: Dict[str, str] = {}
    for line in match.group(1).split("\n"):
        if ":" in line:
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return meta, text[match.end():]


def _strip_display_lines(body: str) -> str:
    """Remove the markdown H1 and the synthetic-data blockquote banner.

    These are display furniture, not clause content, and must not become part
    of a chunk or a citation.
    """
    kept = [
        line
        for line in body.split("\n")
        if not line.startswith("# ") and not line.startswith("> ")
    ]
    return "\n".join(kept)


def load_document(path: str | Path) -> LoadedDocument:
    raw = Path(path).read_text(encoding="utf-8")
    raw = _normalise(raw)
    meta, body = parse_front_matter(raw)
    body = _normalise(_strip_display_lines(body))

    doc_id = meta.get("doc_id") or Path(path).stem
    return LoadedDocument(
        doc_id=doc_id,
        title=meta.get("title", doc_id),
        doc_type=meta.get("doc_type", "regulation"),
        regulation_family=meta.get("regulation_family", "UNKNOWN").upper(),
        jurisdiction=meta.get("jurisdiction", "Synthetica"),
        doc_version=meta.get("doc_version", "1.0"),
        body=body,
        source_path=str(path),
        extra={k: v for k, v in meta.items() if k not in {
            "doc_id", "title", "doc_type", "regulation_family",
            "jurisdiction", "doc_version",
        }},
    )


def load_corpus(corpus_dir: str | Path, pattern: str = "*.md") -> List[LoadedDocument]:
    """Load every corpus document in a deterministic (sorted) order."""
    directory = Path(corpus_dir)
    if not directory.exists():
        raise FileNotFoundError(
            f"Corpus directory not found: {directory}\n"
            "Run `python run.py corpus` first to generate the synthetic corpus."
        )
    files = sorted(directory.glob(pattern))  # sorted -> deterministic chunk ids
    docs = [load_document(f) for f in files]
    log.info("Loaded %d documents from %s", len(docs), directory)
    return docs
