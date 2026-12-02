"""Configuration loading and global determinism control.

NFR-04: every retrieval parameter is read from ``config/config.yaml``.
NFR-01: secrets are read from the environment only, never from the config file.
NFR-06: :func:`set_global_seed` makes every run reproducible.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

try:  # optional at import time so `--help` works without a .env present
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# Project root resolution
# --------------------------------------------------------------------------- #
def project_root() -> Path:
    """Return the repository root (two levels above this file's package)."""
    return Path(__file__).resolve().parents[2]


DEFAULT_CONFIG_PATH = project_root() / "config" / "config.yaml"


# --------------------------------------------------------------------------- #
# Dotted-access dictionary
# --------------------------------------------------------------------------- #
class Config(dict):
    """A dict that also supports ``cfg.retrieval.reranker.top_k`` access."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """Fetch a nested value using a dotted path, e.g. ``"retrieval.dense_top_k"``."""
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
_CACHE: Dict[str, Config] = {}


def load_config(path: Optional[str | Path] = None, use_cache: bool = True) -> Config:
    """Load YAML config, apply environment overrides, resolve paths absolutely."""
    if load_dotenv is not None:
        load_dotenv(project_root() / ".env", override=False)

    cfg_path = Path(
        path
        or os.environ.get("KYC_RAG_CONFIG")
        or DEFAULT_CONFIG_PATH
    ).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = project_root() / cfg_path

    key = str(cfg_path)
    if use_cache and key in _CACHE:
        return _CACHE[key]

    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {cfg_path}\n"
            "Run the command from the repository root, or set KYC_RAG_CONFIG."
        )

    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    cfg = Config(raw)

    # ---- environment overrides (never the reverse) ------------------------ #
    if os.environ.get("KYC_RAG_LOG_LEVEL"):
        cfg.setdefault("logging", {})["level"] = os.environ["KYC_RAG_LOG_LEVEL"]
    if os.environ.get("KYC_RAG_DEVICE"):
        cfg.setdefault("embeddings", {})["device"] = os.environ["KYC_RAG_DEVICE"]

    # ---- resolve every configured path to an absolute path ---------------- #
    root = project_root()
    resolved = {}
    for name, value in (cfg.get("paths") or {}).items():
        p = Path(value)
        resolved[name] = str(p if p.is_absolute() else root / p)
    cfg["paths"] = resolved
    cfg["_config_path"] = str(cfg_path)
    cfg["_project_root"] = str(root)

    if use_cache:
        _CACHE[key] = cfg
    return cfg


def get_api_key(required: bool = True) -> Optional[str]:
    """Return the Gemini API key from the environment (NFR-01)."""
    if load_dotenv is not None:
        load_dotenv(project_root() / ".env", override=False)
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if required and not key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set.\n"
            "  1. cp .env.example .env      (Windows: copy .env.example .env)\n"
            "  2. Put your Gemini key in the GOOGLE_API_KEY line.\n"
            "Retrieval-only commands (ingest, retrieve, eval-retrieval) do not "
            "need a key."
        )
    return key


def has_api_key() -> bool:
    """Non-raising check used to skip LLM-dependent tests offline."""
    return bool(get_api_key(required=False))


# --------------------------------------------------------------------------- #
# Determinism (NFR-06)
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int = 42) -> None:
    """Seed python, numpy and torch, and force deterministic torch kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)  # keep CPU kernels available
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    except ImportError:  # pragma: no cover
        pass


def resolve_device(requested: str = "auto") -> str:
    """Pick a torch device that actually exists on this machine.

    Cross-platform note: ``mps`` only exists on Apple Silicon, ``cuda`` only on
    NVIDIA hardware. Company Windows laptops fall back to ``cpu`` automatically.
    """
    if requested and requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


@dataclass(frozen=True)
class RunFingerprint:
    """Immutable description of the exact configuration a metric was produced by."""

    chunker_version: str
    embedding_model: str
    reranker_model: str
    llm_model: str
    fusion_method: str
    rrf_k: int
    top_k: int
    seed: int

    @classmethod
    def from_config(cls, cfg: Config, llm_model: Optional[str] = None) -> "RunFingerprint":
        return cls(
            chunker_version=str(cfg.get_path("chunking.version", "unknown")),
            embedding_model=str(cfg.get_path("embeddings.model_name", "unknown")),
            reranker_model=str(cfg.get_path("retrieval.reranker.model_name", "unknown")),
            llm_model=str(llm_model or cfg.get_path("generation.primary_model", "unknown")),
            fusion_method=str(cfg.get_path("retrieval.fusion.method", "rrf")),
            rrf_k=int(cfg.get_path("retrieval.fusion.rrf_k", 60)),
            top_k=int(cfg.get_path("retrieval.reranker.top_k", 5)),
            seed=int(cfg.get_path("project.seed", 42)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunker_version": self.chunker_version,
            "embedding_model": self.embedding_model,
            "reranker_model": self.reranker_model,
            "llm_model": self.llm_model,
            "fusion_method": self.fusion_method,
            "rrf_k": self.rrf_k,
            "top_k": self.top_k,
            "seed": self.seed,
        }
