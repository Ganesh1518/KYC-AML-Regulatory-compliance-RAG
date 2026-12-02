"""Query transformation and obligation routing (rubric 7.3 / AC-07).

Three transformation modes, selected automatically by query shape:

REWRITE    - a short or elliptical query is expanded into full domain
             vocabulary. "PEP rules?" carries almost no lexical signal for BM25
             and little semantic signal for a bi-encoder; the rewritten form
             "What enhanced due diligence requirements apply to politically
             exposed persons?" carries both.

EXPAND     - domain synonyms are appended so lexical retrieval can fire on the
             corpus's own wording. A user typing "STR" will never match a clause
             that only ever says "Suspicious Transaction Report" under BM25.

DECOMPOSE  - a multi-part question is split into independent sub-questions,
             each retrieved separately, with the union reranked. A single
             embedding of a two-part question sits between the two answers in
             vector space and may retrieve neither cleanly.

OBLIGATION ROUTING (good-to-have) predicts the regulation family - KYC, AML or
SANCTIONS - before retrieval, and the prediction is applied as a soft score
boost rather than a hard filter, so a misroute degrades ranking instead of
making the correct clause unreachable.

Every transformation has a deterministic rule-based path that runs without any
LLM call, so retrieval-only evaluation is fully reproducible offline.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from ..logging_utils import get_logger
from ..schemas import QueryTransformMode, RegulationFamily, TransformedQuery

log = get_logger("retrieval.query_transform")

# --------------------------------------------------------------------------- #
# Domain lexicon: acronym / synonym expansion
# --------------------------------------------------------------------------- #
SYNONYMS: Dict[str, List[str]] = {
    "str": ["suspicious transaction report", "suspicious activity report"],
    "sar": ["suspicious activity report", "suspicious transaction report"],
    "ctr": ["cash transaction report", "threshold transaction report"],
    "pep": ["politically exposed person"],
    "peps": ["politically exposed persons"],
    "cdd": ["customer due diligence"],
    "edd": ["enhanced due diligence"],
    "sdd": ["simplified due diligence"],
    "kyc": ["know your customer", "customer identification"],
    "aml": ["anti money laundering", "money laundering prevention"],
    "cft": ["counter terrorist financing", "terrorist financing"],
    "ubo": ["ultimate beneficial owner", "beneficial ownership"],
    "bo": ["beneficial owner"],
    "mlro": ["money laundering reporting officer"],
    "fiu": ["financial intelligence unit"],
    "tbml": ["trade based money laundering"],
    "vasp": ["virtual asset service provider"],
    "sow": ["source of wealth"],
    "sof": ["source of funds"],
    "tm": ["transaction monitoring"],
    "ofac": ["sanctions screening", "designated party"],
    "onboarding": ["account opening", "establishing a business relationship"],
    "freeze": ["asset freezing", "blocking"],
    "timeline": ["deadline", "reporting timeline", "within calendar days"],
    "threshold": ["reporting threshold", "limit", "value trigger"],
    "refresh": ["periodic review", "review frequency"],
}

# --------------------------------------------------------------------------- #
# Obligation routing keyword weights
# --------------------------------------------------------------------------- #
FAMILY_KEYWORDS: Dict[str, Dict[str, float]] = {
    "SANCTIONS": {
        "sanction": 3.0, "sanctions": 3.0, "designated": 2.5, "designation": 2.5,
        "freeze": 2.5, "freezing": 2.5, "blocked": 2.0, "screening": 1.5,
        "ofac": 3.0, "fuzzy": 1.5, "match": 1.0, "list": 0.8, "embargo": 3.0,
        "sectoral": 2.5, "licence": 1.2, "evasion": 1.5, "vessel": 1.5,
    },
    "AML": {
        "suspicious": 3.0, "str": 3.0, "sar": 3.0, "laundering": 3.0,
        "structuring": 2.5, "typology": 2.0, "red flag": 2.0, "monitoring": 1.8,
        "alert": 1.5, "mlro": 2.0, "fiu": 2.0, "cash transaction": 2.0,
        "threshold": 1.2, "tipping": 2.5, "correspondent": 1.5, "mule": 2.0,
        "layering": 2.0, "placement": 1.5, "trade based": 2.5, "reporting": 1.2,
    },
    "KYC": {
        "identification": 2.5, "identity": 2.5, "verify": 2.0, "verification": 2.0,
        "beneficial owner": 3.0, "ownership": 2.0, "cdd": 2.5, "edd": 2.5,
        "due diligence": 2.5, "pep": 2.5, "politically exposed": 3.0,
        "onboarding": 2.0, "periodic review": 2.5, "refresh": 2.0,
        "retention": 2.0, "record": 1.5, "risk rating": 2.0, "source of wealth": 2.0,
        "simplified": 2.0, "customer": 1.0,
    },
}

_MULTIPART_MARKERS = (
    " and also ", " as well as ", " and what ", " and how ", " and when ",
    " and which ", " and who ", "; ", " plus ", " along with ", " and the ",
)


# --------------------------------------------------------------------------- #
# Deterministic (rule-based) transformations
# --------------------------------------------------------------------------- #
def route_obligation(query: str) -> Tuple[str, float]:
    """Predict the regulation family from keyword evidence.

    Returns ``(family, confidence)`` where confidence is the winning family's
    share of total keyword mass, so a query matching several families honestly
    reports low confidence.
    """
    text = f" {query.lower()} "
    scores = {
        family: sum(weight for term, weight in terms.items() if term in text)
        for family, terms in FAMILY_KEYWORDS.items()
    }
    total = sum(scores.values())
    if total <= 0:
        return RegulationFamily.UNKNOWN.value, 0.0
    family = max(scores, key=lambda f: (scores[f], f))
    return family, round(scores[family] / total, 4)


def expand_terms(query: str) -> List[str]:
    """Return domain synonyms triggered by tokens present in the query."""
    text = query.lower()
    tokens = set(re.findall(r"[a-z]+", text))
    out: List[str] = []
    for key, expansions in SYNONYMS.items():
        hit = key in tokens if " " not in key else key in text
        if hit:
            out.extend(e for e in expansions if e not in text)
    seen: set[str] = set()
    return [t for t in out if not (t in seen or seen.add(t))]


def is_multipart(query: str) -> bool:
    """Heuristic detection of a multi-part question."""
    lowered = f" {query.lower()} "
    if lowered.count("?") > 1:
        return True
    if any(marker in lowered for marker in _MULTIPART_MARKERS):
        return True
    interrogatives = sum(
        lowered.count(w) for w in (" what ", " when ", " how ", " which ", " who ", " why ")
    )
    return interrogatives >= 2


def rule_decompose(query: str) -> List[str]:
    """Split a multi-part question into sub-questions without an LLM."""
    parts = re.split(r"\?|;|\band also\b|\bas well as\b", query, flags=re.IGNORECASE)
    subs = [p.strip(" ,.") for p in parts if len(p.strip()) > 12]
    if len(subs) < 2:
        subs = [
            p.strip(" ,.")
            for p in re.split(r"\band\s+(?=what|when|how|which|who|the)\b",
                              query, flags=re.IGNORECASE)
            if len(p.strip()) > 12
        ]
    return subs[:4] if len(subs) >= 2 else []


def rule_rewrite(query: str) -> str:
    """Deterministically expand acronyms in place for a fuller lexical form."""
    rewritten = query.strip()
    for acronym, expansions in SYNONYMS.items():
        if len(acronym) > 4 or not expansions:
            continue
        pattern = re.compile(rf"\b{re.escape(acronym)}\b", re.IGNORECASE)
        if pattern.search(rewritten):
            rewritten = pattern.sub(f"{acronym.upper()} ({expansions[0]})", rewritten, count=1)
    return rewritten


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
_LLM_PROMPT = """You rewrite compliance questions for a retrieval system over a \
KYC/AML regulatory corpus.

Return ONLY a JSON object, no markdown fences, with exactly these keys:
{{
  "rewritten": "<the question restated with full domain vocabulary, acronyms expanded>",
  "subqueries": ["<sub-question 1>", "<sub-question 2>"],
  "expansion_terms": ["<synonym or related term>"],
  "family": "<KYC or AML or SANCTIONS or UNKNOWN>"
}}

Rules:
- "subqueries" must be an empty list unless the question genuinely has multiple parts.
- Never invent facts, thresholds or clause numbers. Only rephrase.
- Maximum {max_subqueries} subqueries.

Question: {question}"""


class QueryTransformer:
    """Applies rewrite / expand / decompose plus obligation routing."""

    def __init__(self, cfg: Dict[str, Any], llm: Optional[Any] = None):
        qt = ((cfg.get("retrieval") or {}).get("query_transform") or {})
        self.enabled: bool = bool(qt.get("enabled", True))
        self.mode: str = str(qt.get("mode", "auto"))
        self.max_subqueries: int = int(qt.get("max_subqueries", 4))
        self.use_llm: bool = bool(qt.get("use_llm", True))
        self.routing_enabled: bool = bool(qt.get("obligation_routing", True))
        self.llm = llm

    def transform(self, query: str) -> TransformedQuery:
        family, confidence = (
            route_obligation(query) if self.routing_enabled
            else (RegulationFamily.UNKNOWN.value, 0.0)
        )
        result = TransformedQuery(
            original=query.strip(),
            routed_family=family,
            routing_confidence=confidence,
        )
        if not self.enabled or self.mode == "off":
            result.mode = QueryTransformMode.NONE.value
            return result

        if self.use_llm and self.llm is not None:
            llm_result = self._llm_transform(query, result)
            if llm_result is not None:
                return llm_result

        return self._rule_transform(query, result)

    # -- deterministic path ------------------------------------------------ #
    def _rule_transform(self, query: str, result: TransformedQuery) -> TransformedQuery:
        result.used_llm = False
        result.expansion_terms = expand_terms(query)

        if self.mode in ("auto", "decompose") and is_multipart(query):
            subs = rule_decompose(query)
            if subs:
                result.subqueries = subs[: self.max_subqueries]
                result.mode = QueryTransformMode.DECOMPOSE.value
                result.rewritten = rule_rewrite(query)
                return result

        if self.mode in ("auto", "rewrite"):
            rewritten = rule_rewrite(query)
            if rewritten != query.strip():
                result.rewritten = rewritten
                result.mode = QueryTransformMode.REWRITE.value
                return result

        if result.expansion_terms:
            result.rewritten = f"{query.strip()} {' '.join(result.expansion_terms[:5])}"
            result.mode = QueryTransformMode.EXPAND.value
            return result

        result.mode = QueryTransformMode.NONE.value
        return result

    # -- LLM path ---------------------------------------------------------- #
    def _llm_transform(self, query: str, result: TransformedQuery
                       ) -> Optional[TransformedQuery]:
        try:
            raw = self.llm.complete(
                _LLM_PROMPT.format(question=query, max_subqueries=self.max_subqueries)
            )
            payload = _extract_json(raw)
            if not payload:
                return None

            result.used_llm = True
            result.rewritten = str(payload.get("rewritten", "") or "").strip()
            subs = [str(s).strip() for s in (payload.get("subqueries") or []) if str(s).strip()]
            result.subqueries = subs[: self.max_subqueries]
            terms = [str(t).strip() for t in (payload.get("expansion_terms") or []) if str(t).strip()]
            # Union with the deterministic lexicon so acronyms are never missed.
            result.expansion_terms = list(dict.fromkeys(terms + expand_terms(query)))

            family = str(payload.get("family", "") or "").upper()
            if family in {"KYC", "AML", "SANCTIONS"} and result.routing_confidence < 0.6:
                result.routed_family = family
                result.routing_confidence = max(result.routing_confidence, 0.6)

            if result.subqueries:
                result.mode = QueryTransformMode.DECOMPOSE.value
            elif result.rewritten and result.rewritten != query.strip():
                result.mode = QueryTransformMode.REWRITE.value
            elif result.expansion_terms:
                result.mode = QueryTransformMode.EXPAND.value
            else:
                result.mode = QueryTransformMode.NONE.value
            return result
        except Exception as exc:  # pragma: no cover - network dependent
            log.warning("LLM query transformation failed (%s); using rules.", exc)
            return None


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object out of an LLM response, tolerating code fences."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def build_query_transformer(cfg: Dict[str, Any], llm: Optional[Any] = None) -> QueryTransformer:
    return QueryTransformer(cfg, llm)
