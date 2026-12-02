"""Render the synthetic corpus to disk as clause-numbered Markdown documents.

AC-01: produces >= 30 documents covering synthetic KYC/AML regulation
analogues, sanctions-screening guidance, the bank's CDD/EDD policy, a red-flag
typology catalogue and suspicious-activity reporting procedures.

The generator is deterministic: running it twice produces byte-identical files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from ..logging_utils import get_logger
from .corpus_data2 import all_documents

log = get_logger("corpus")

FRONT_MATTER_KEYS = (
    "doc_id",
    "title",
    "doc_type",
    "regulation_family",
    "jurisdiction",
    "doc_version",
)


def render_document(doc: Dict[str, Any]) -> str:
    """Render one document dict into clause-numbered Markdown."""
    lines: List[str] = []

    # --- deterministic YAML-ish front matter (parsed back by the loader) ----
    lines.append("---")
    lines.append(f"doc_id: {doc['doc_id']}")
    lines.append(f"title: {doc['title']}")
    lines.append(f"doc_type: {doc['doc_type']}")
    lines.append(f"regulation_family: {doc['regulation_family']}")
    lines.append(f"jurisdiction: {doc.get('jurisdiction', 'Synthetica')}")
    lines.append(f"doc_version: {doc.get('doc_version', '1.0')}")
    lines.append("synthetic: true")
    lines.append("---")
    lines.append("")
    lines.append(f"# {doc['doc_id']} - {doc['title']}")
    lines.append("")
    lines.append(
        "> SYNTHETIC DOCUMENT. Generated for a training exercise. This is not "
        "real regulation and contains no real customer or confidential data."
    )
    lines.append("")

    for section in doc["sections"]:
        lines.append(f"{section['id']} {section['heading']}")
        lines.append("")
        for clause_id, clause_heading, clause_text in section["clauses"]:
            # The clause line itself is what the clause_regex matches.
            lines.append(f"{clause_id} {clause_heading}")
            lines.append(clause_text)
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_corpus(output_dir: str | Path, force: bool = True) -> Dict[str, Any]:
    """Write all synthetic documents to ``output_dir``.

    Returns a manifest describing the generated corpus.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    docs = all_documents()
    manifest_entries: List[Dict[str, Any]] = []
    n_clauses = 0

    for doc in docs:
        path = out / f"{doc['doc_id']}.md"
        content = render_document(doc)
        if force or not path.exists():
            path.write_text(content, encoding="utf-8")
        clause_count = sum(len(s["clauses"]) for s in doc["sections"])
        n_clauses += clause_count
        manifest_entries.append(
            {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "doc_type": doc["doc_type"],
                "regulation_family": doc["regulation_family"],
                "doc_version": doc.get("doc_version", "1.0"),
                "n_sections": len(doc["sections"]),
                "n_clauses": clause_count,
                "file": path.name,
                "chars": len(content),
            }
        )

    families: Dict[str, int] = {}
    types: Dict[str, int] = {}
    for entry in manifest_entries:
        families[entry["regulation_family"]] = families.get(entry["regulation_family"], 0) + 1
        types[entry["doc_type"]] = types.get(entry["doc_type"], 0) + 1

    manifest = {
        "n_documents": len(docs),
        "n_clauses": n_clauses,
        "by_family": families,
        "by_doc_type": types,
        "documents": manifest_entries,
        "synthetic": True,
        "note": "All content invented for a training exercise. No real data.",
    }
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log.info(
        "Corpus generated: %d documents, %d clauses -> %s",
        len(docs),
        n_clauses,
        out,
    )
    if len(docs) < 30:
        log.warning("AC-01 requires >= 30 documents; only %d generated.", len(docs))
    return manifest


if __name__ == "__main__":  # pragma: no cover
    from ..config import load_config
    from ..logging_utils import setup_logging

    cfg = load_config()
    setup_logging(cfg.get_path("logging.level", "INFO"))
    generate_corpus(cfg["paths"]["corpus_dir"])
