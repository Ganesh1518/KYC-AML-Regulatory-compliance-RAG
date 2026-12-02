"""Streamlit UI with citation highlighting (good-to-have, Merit/Distinction band).

Run:  streamlit run src/kyc_rag/app/streamlit_app.py
  or: python run.py ui
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

# Make `src` importable when Streamlit runs this file directly.
_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import streamlit as st  # noqa: E402

from kyc_rag.config import has_api_key, load_config, set_global_seed  # noqa: E402
from kyc_rag.logging_utils import setup_logging  # noqa: E402

st.set_page_config(
    page_title="KYC/AML Compliance RAG Assistant",
    page_icon="",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading indexes and models ...")
def _load(model_name: str):
    cfg = load_config()
    setup_logging(cfg.get_path("logging.level", "INFO"), cfg["paths"]["logs_dir"])
    set_global_seed(int(cfg.get_path("project.seed", 42)))
    from kyc_rag.assistant import build_assistant

    return cfg, build_assistant(cfg, model_name)


def _highlight(text: str, quote: str) -> str:
    """Wrap the cited span inside the clause text so provenance is visible."""
    safe_text = html.escape(text)
    snippet = (quote or "").strip()
    if snippet and len(snippet) > 12:
        safe_quote = html.escape(snippet)
        if safe_quote in safe_text:
            safe_text = safe_text.replace(
                safe_quote,
                f'<mark style="background:#ffe89a;padding:1px 2px;">{safe_quote}</mark>',
                1,
            )
    return safe_text


def main() -> None:
    st.title("KYC / AML Regulatory Compliance Assistant")
    st.caption(
        "Retrieval-augmented over a synthetic KYC/AML/sanctions corpus. "
        "Informational only - not legal or compliance advice."
    )

    with st.sidebar:
        st.header("Configuration")
        try:
            base_cfg = load_config()
            candidates = list(
                base_cfg.get_path("generation.candidate_models", ["gemini-2.0-flash"])
            )
        except Exception:
            candidates = ["gemini-2.0-flash"]
        model_name = st.selectbox("Generator model", candidates, index=0)
        top_k = st.slider("Final top-K after reranking", 1, 12, 5)
        show_debug = st.checkbox("Show retrieval diagnostics", value=True)

        if not has_api_key():
            st.warning(
                "GOOGLE_API_KEY is not set. The app will run in retrieval-only "
                "mode. Copy `.env.example` to `.env` and add your key."
            )

    try:
        cfg, assistant = _load(model_name)
    except FileNotFoundError as exc:
        st.error(f"{exc}\n\nRun `python run.py ingest` first.")
        return

    with st.sidebar:
        st.divider()
        st.subheader("Index")
        st.metric("Indexed clauses", len(assistant.retriever.vs))
        st.caption(
            f"Embeddings: `{cfg.get_path('embeddings.model_name')}`\n\n"
            f"Reranker: `{cfg.get_path('retrieval.reranker.model_name')}`\n\n"
            f"Fusion: `{cfg.get_path('retrieval.fusion.method')}` "
            f"(k={cfg.get_path('retrieval.fusion.rrf_k')})"
        )

    examples = [
        "What is the reporting timeline for filing a suspicious transaction report?",
        "What enhanced due diligence applies to a politically exposed person?",
        "What is the beneficial ownership threshold?",
        "How quickly must funds be frozen after a confirmed sanctions match?",
        "What is the GDPR data subject access request deadline?",
    ]
    chosen = st.selectbox("Example questions", ["-- type your own --"] + examples)
    default = "" if chosen.startswith("--") else chosen
    question = st.text_area("Question", value=default, height=90)

    if not st.button("Ask", type="primary") or not question.strip():
        return

    with st.spinner("Retrieving and generating ..."):
        answer = assistant.ask(question.strip(), top_k=top_k)

    st.divider()
    if answer.abstained:
        st.warning("**Abstained** - the corpus does not support a grounded answer.")
        st.write(answer.abstention_reason)
    else:
        st.success("Answer grounded in the cited clauses")
        st.markdown(answer.answer)

        obligation = answer.obligation
        cols = st.columns(2)
        cols[0].metric("Confidence", f"{answer.confidence:.2f}")
        cols[1].metric("Grounding", f"{answer.grounding_score:.2f}")
        # st.metric truncates; thresholds and timelines are full sentences.
        st.markdown(
            f"**Threshold:** {obligation.threshold or '-'}  \n"
            f"**Timeline:** {obligation.timeline or '-'}"
        )

        st.subheader("Obligation detail")
        st.json(
            {
                "applicable_rule": obligation.applicable_rule,
                "regulation_family": obligation.regulation_family,
                "threshold": obligation.threshold,
                "timeline": obligation.timeline,
                "required_action": obligation.required_action,
                "responsible_party": obligation.responsible_party,
            }
        )

        st.subheader("Citations")
        chunk_by_citation = {}
        for chunk_id in answer.retrieved_chunk_ids:
            chunk = assistant.retriever.vs.get(chunk_id)
            if chunk is not None:
                chunk_by_citation[chunk.metadata.citation_id] = chunk

        for citation in answer.citations:
            with st.expander(
                f"{citation.doc_id} - clause {citation.section_path} - {citation.heading}",
                expanded=True,
            ):
                chunk = chunk_by_citation.get(citation.citation_id)
                body = chunk.text if chunk else (citation.quote or "")
                st.markdown(
                    f'<div style="font-size:0.92rem;line-height:1.55;">'
                    f"{_highlight(body, citation.quote)}</div>",
                    unsafe_allow_html=True,
                )
                st.caption(f"Source: {citation.doc_title}")

    if show_debug:
        st.divider()
        st.subheader("Retrieval diagnostics")
        result = assistant.retrieve(question.strip(), top_k=top_k)
        transformed = result.transformed
        if transformed:
            st.write(
                {
                    "transform_mode": transformed.mode,
                    "used_llm": transformed.used_llm,
                    "rewritten": transformed.rewritten,
                    "subqueries": transformed.subqueries,
                    "routed_family": transformed.routed_family,
                    "routing_confidence": transformed.routing_confidence,
                }
            )
        st.write(
            {
                "dense_candidates": result.n_dense_candidates,
                "sparse_candidates": result.n_sparse_candidates,
                "fused_candidates": result.n_fused_candidates,
                "corrective_retries": result.corrective_retries,
                "retrieval_latency_ms": round(result.latency_ms, 1),
            }
        )
        rows = [
            {
                "rank": i,
                "citation": c.metadata.citation_id,
                "family": c.metadata.regulation_family,
                "dense": None if c.dense_score is None else round(c.dense_score, 4),
                "sparse": None if c.sparse_score is None else round(c.sparse_score, 4),
                "fused": None if c.fused_score is None else round(c.fused_score, 6),
                "rerank": None if c.rerank_score is None else round(c.rerank_score, 4),
            }
            for i, c in enumerate(result.chunks, start=1)
        ]
        st.dataframe(rows, use_container_width=True)

    st.divider()
    st.caption(answer.disclaimer)


if __name__ == "__main__":
    main()
