"""Google Gemini client (the only approved model provider).

NFR-05: provider calls implement bounded exponential-backoff retries and fail
gracefully with a clear error or a safe fallback rather than crashing the
pipeline.

Determinism: ``temperature=0.0`` and ``top_p=1.0`` are set for every call.
Gemini is not bit-for-bit deterministic even at temperature 0, which is exactly
why the rubric's Deterministic parameters are scored in Python from committed
artefacts rather than by model judgment.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from ..config import get_api_key
from ..logging_utils import get_logger

log = get_logger("generation.llm")


_NON_RETRYABLE = (
    "API_KEY_INVALID", "API key not valid", "PERMISSION_DENIED",
    "UNAUTHENTICATED", "invalid_api_key", "API_KEY_SERVICE_BLOCKED",
    "RESOURCE_EXHAUSTED", "exceeded your current quota",
    "PerProjectPerModel-FreeTier",
)


def _is_non_retryable(exc):
    """Auth, permission and daily-quota errors never succeed on retry."""
    text = str(exc)
    return any(marker in text for marker in _NON_RETRYABLE)


class LLMError(RuntimeError):
    """Raised when the provider cannot be reached after all retries."""


class GeminiLLM:
    """Thin wrapper over ``ChatGoogleGenerativeAI`` with retry and cost accounting."""

    def __init__(self, cfg: Dict[str, Any], model_name: Optional[str] = None):
        gen = (cfg.get("generation") or {})
        self.model_name: str = str(model_name or gen.get("primary_model", "gemini-2.0-flash"))
        self.temperature: float = float(gen.get("temperature", 0.0))
        self.top_p: float = float(gen.get("top_p", 1.0))
        self.max_output_tokens: int = int(gen.get("max_output_tokens", 2048))
        self.timeout: int = int(gen.get("timeout_seconds", 90))

        retries = gen.get("retries") or {}
        self.max_attempts: int = int(retries.get("max_attempts", 3))
        self.initial_backoff: float = float(retries.get("initial_backoff_seconds", 2.0))
        self.backoff_multiplier: float = float(retries.get("backoff_multiplier", 2.0))

        self._client = None
        self.call_count = 0
        self.total_prompt_chars = 0
        self.total_completion_chars = 0
        self.total_latency_ms = 0.0

    # ------------------------------------------------------------------ #
    @property
    def client(self):
        if self._client is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            api_key = get_api_key(required=True)
            log.info("Initialising Gemini model %s", self.model_name)
            self._client = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=api_key,
                temperature=self.temperature,
                top_p=self.top_p,
                max_output_tokens=self.max_output_tokens,
                timeout=self.timeout,
                max_retries=0,          # retry policy is owned by this class
            )
        return self._client

    # ------------------------------------------------------------------ #
    def complete(self, prompt: str, system: Optional[str] = None) -> str:
        """Single-turn completion with bounded exponential backoff."""
        messages: List[Any] = []
        if system:
            from langchain_core.messages import SystemMessage

            messages.append(SystemMessage(content=system))
        from langchain_core.messages import HumanMessage

        messages.append(HumanMessage(content=prompt))

        backoff = self.initial_backoff
        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_attempts + 1):
            started = time.perf_counter()
            try:
                response = self.client.invoke(messages)
                elapsed_ms = (time.perf_counter() - started) * 1000.0

                text = getattr(response, "content", "") or ""
                if isinstance(text, list):  # some SDK versions return blocks
                    text = "".join(
                        block.get("text", "") if isinstance(block, dict) else str(block)
                        for block in text
                    )

                self.call_count += 1
                self.total_prompt_chars += len(prompt) + len(system or "")
                self.total_completion_chars += len(text)
                self.total_latency_ms += elapsed_ms
                return str(text)

            except Exception as exc:  # pragma: no cover - network dependent
                last_error = exc
                if _is_non_retryable(exc):
                    raise LLMError(
                        "Gemini rejected the request in a way retrying cannot "
                        "fix (auth or daily quota). Provider said: " + str(exc)
                    ) from exc
                if attempt >= self.max_attempts:
                    break
                log.warning(
                    "Gemini call failed (attempt %d/%d): %s: %s. Retrying in %.1fs",
                    attempt, self.max_attempts, type(exc).__name__, exc, backoff,
                )
                time.sleep(backoff)
                backoff *= self.backoff_multiplier

        raise LLMError(
            f"Gemini call failed after {self.max_attempts} attempts: "
            f"{type(last_error).__name__}: {last_error}"
        )

    def complete_safe(self, prompt: str, system: Optional[str] = None,
                      fallback: str = "") -> str:
        """Never raises. Returns ``fallback`` when the provider is unreachable."""
        try:
            return self.complete(prompt, system)
        except Exception as exc:  # pragma: no cover
            log.error("LLM call failed, returning safe fallback: %s", exc)
            return fallback

    # ------------------------------------------------------------------ #
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Character-based token estimate (~4 chars/token for English)."""
        return max(1, int(len(text) / 4))

    def usage_summary(self) -> Dict[str, Any]:
        """Cost/latency accounting for the report required by rubric 7.6."""
        prompt_tokens = self.estimate_tokens("x" * self.total_prompt_chars)
        completion_tokens = self.estimate_tokens("x" * self.total_completion_chars)
        return {
            "model": self.model_name,
            "calls": self.call_count,
            "est_prompt_tokens": prompt_tokens,
            "est_completion_tokens": completion_tokens,
            "est_total_tokens": prompt_tokens + completion_tokens,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "mean_latency_ms": round(
                self.total_latency_ms / self.call_count, 1
            ) if self.call_count else 0.0,
        }

    def reset_usage(self) -> None:
        self.call_count = 0
        self.total_prompt_chars = 0
        self.total_completion_chars = 0
        self.total_latency_ms = 0.0


def build_llm(cfg: Dict[str, Any], model_name: Optional[str] = None) -> GeminiLLM:
    return GeminiLLM(cfg, model_name)


def build_langchain_llm(cfg: Dict[str, Any], model_name: Optional[str] = None):
    """Return a raw LangChain chat model, required by the RAGAS judge wrapper."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    gen = (cfg.get("generation") or {})
    return ChatGoogleGenerativeAI(
        model=str(model_name or gen.get("primary_model", "gemini-2.0-flash")),
        google_api_key=get_api_key(required=True),
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=int(gen.get("max_output_tokens", 2048)),
        timeout=int(gen.get("timeout_seconds", 90)),
    )
