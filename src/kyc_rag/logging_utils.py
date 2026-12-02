"""Logging with synthetic-PII masking and a JSONL run trail.

NFR-03: PII is synthetic and is masked before it is ever written to a log.
NFR-08: every query/answer pair is logged with its provenance.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

# --------------------------------------------------------------------------- #
# PII masking patterns (applied to anything written to disk or stdout)
# --------------------------------------------------------------------------- #
_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "<EMAIL_REDACTED>"),
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "<CARD_REDACTED>"),
    (re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"), "<IBAN_REDACTED>"),
    (re.compile(r"\bACC[- ]?\d{6,}\b", re.IGNORECASE), "<ACCOUNT_REDACTED>"),
    (re.compile(r"\b\+?\d{1,3}[- ]?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}\b"), "<PHONE_REDACTED>"),
    (re.compile(r"\b[A-Z]{1,2}\d{7,9}\b"), "<ID_REDACTED>"),
]


def mask_pii(text: Any) -> Any:
    """Replace anything resembling PII with a stable placeholder token."""
    if not isinstance(text, str):
        return text
    out = text
    for pattern, replacement in _PII_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def mask_structure(obj: Any) -> Any:
    """Recursively mask PII inside nested dict/list structures."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {k: mask_structure(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [mask_structure(v) for v in obj]
    return obj


class _MaskingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return mask_pii(super().format(record))


_CONFIGURED = False


def setup_logging(level: str = "INFO", log_dir: Optional[str] = None) -> logging.Logger:
    """Configure root logging once. Safe to call repeatedly."""
    global _CONFIGURED
    logger = logging.getLogger("kyc_rag")
    if _CONFIGURED:
        return logger

    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.handlers.clear()
    logger.propagate = False

    fmt = _MaskingFormatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / "kyc_rag.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    # Silence noisy third-party loggers on a laptop console.
    for noisy in ("httpx", "urllib3", "sentence_transformers", "faiss", "datasets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    return logger


def get_logger(name: str = "kyc_rag") -> logging.Logger:
    return logging.getLogger(name if name.startswith("kyc_rag") else f"kyc_rag.{name}")


# --------------------------------------------------------------------------- #
# JSONL run trail (NFR-08)
# --------------------------------------------------------------------------- #
class RunLogger:
    """Append-only JSONL trail of every query, answer and provenance record."""

    def __init__(self, log_dir: str, filename: str = "runs.jsonl", mask: bool = True):
        self.path = Path(log_dir) / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mask = mask

    def log(self, event: str, payload: Dict[str, Any]) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **(mask_structure(payload) if self.mask else payload),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
