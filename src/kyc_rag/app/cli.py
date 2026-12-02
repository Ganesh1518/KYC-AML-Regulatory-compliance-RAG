"""Command-line interface.

NFR-02: `python run.py all` performs corpus generation, ingestion, evaluation
and the model comparison end to end in a single documented command.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import has_api_key, load_config, set_global_seed
from ..logging_utils import get_logger, setup_logging

log = get_logger("cli")


# --------------------------------------------------------------------------- #
def _bootstrap(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(getattr(args, "config", None))
    setup_logging(
        getattr(args, "log_level", None) or cfg.get_path("logging.level", "INFO"),
        cfg["paths"]["logs_dir"],
    )
    set_global_seed(int(cfg.get_path("project.seed", 42)))
    return cfg


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_corpus(args: argparse.Namespace) -> int:
    from ..corpus.generate_corpus import generate_corpus

    cfg = _bootstrap(args)
    manifest = generate_corpus(cfg["paths"]["corpus_dir"], force=True)
    print(f"\nGenerated {manifest['n_documents']} synthetic documents "
          f"({manifest['n_clauses']} clauses) in {cfg['paths']['corpus_dir']}")
    print(f"By family:    {manifest['by_family']}")
    print(f"By doc type:  {manifest['by_doc_type']}")
    if manifest["n_documents"] < 30:
        print("WARNING: AC-01 requires at least 30 documents.")
        return 1
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from ..ingest.indexer import ingest

    cfg = _bootstrap(args)
    corpus_dir = Path(cfg["paths"]["corpus_dir"])
    if not any(corpus_dir.glob("*.md")):
        log.info("Corpus is empty; generating it first.")
        from ..corpus.generate_corpus import generate_corpus

        generate_corpus(corpus_dir, force=True)

    state = ingest(cfg, force=args.force)
    print("\nIngestion summary")
    print("-" * 60)
    for key in ("n_documents", "n_chunks", "embedding_model", "embedding_dimension",
                "vector_store_backend", "index_type", "chunker_version",
                "elapsed_seconds", "skipped"):
        if key in state:
            print(f"  {key:24s}: {state[key]}")
    if "chunk_tokens" in state:
        print(f"  {'chunk token stats':24s}: {state['chunk_tokens']}")
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    from ..retrieval.pipeline import build_retriever

    cfg = _bootstrap(args)
    retriever = build_retriever(cfg)
    result = retriever.retrieve(args.question, top_k=args.top_k)

    transformed = result.transformed
    print(f"\nQuery:            {result.query}")
    if transformed:
        print(f"Transform mode:   {transformed.mode} (llm={transformed.used_llm})")
        if transformed.rewritten:
            print(f"Rewritten:        {transformed.rewritten}")
        if transformed.subqueries:
            for i, sub in enumerate(transformed.subqueries, start=1):
                print(f"  sub-query {i}:    {sub}")
        print(f"Routed family:    {transformed.routed_family} "
              f"(confidence {transformed.routing_confidence:.2f})")
    print(f"Candidates:       dense={result.n_dense_candidates} "
          f"sparse={result.n_sparse_candidates} fused={result.n_fused_candidates}")
    print(f"Corrective passes: {result.corrective_retries}")
    print(f"Latency:          {result.latency_ms:.1f} ms")
    print("-" * 78)

    for i, chunk in enumerate(result.chunks, start=1):
        meta = chunk.metadata
        print(f"\n[{i}] {meta.citation_id}  ({meta.regulation_family} / {meta.doc_type})")
        print(f"    heading : {meta.heading}")
        print(f"    scores  : dense={_f(chunk.dense_score)} sparse={_f(chunk.sparse_score)} "
              f"fused={_f(chunk.fused_score)} rerank={_f(chunk.rerank_score)}")
        text = chunk.text.replace("\n", " ")
        print(f"    text    : {text[:260]}{'...' if len(text) > 260 else ''}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from ..assistant import build_assistant

    cfg = _bootstrap(args)
    if not has_api_key():
        print("\nGOOGLE_API_KEY is not set, so generation is unavailable.")
        print("Copy .env.example to .env and add your key, or use "
              "`python run.py retrieve` for retrieval-only output.\n")
        return 2

    assistant = build_assistant(cfg, model_name=args.model)
    answer = assistant.ask(args.question, top_k=args.top_k)

    if args.json:
        print(json.dumps(answer.model_dump(), indent=2, default=str))
        return 0

    print("\n" + "=" * 78)
    print(f"QUESTION: {answer.question}")
    print("=" * 78)
    if answer.abstained:
        print("\nSTATUS: ABSTAINED")
        print(f"\nReason: {answer.abstention_reason}")
    else:
        print(f"\nANSWER:\n{answer.answer}")
        print("\nCITATIONS:")
        for citation in answer.citations:
            print(f"  - {citation.doc_id} clause {citation.section_path} "
                  f"({citation.heading})")
            if citation.quote:
                print(f"      \"{citation.quote[:150]}\"")
        obligation = answer.obligation
        print("\nOBLIGATION DETAIL:")
        print(f"  applicable rule : {obligation.applicable_rule or '-'}")
        print(f"  family          : {obligation.regulation_family}")
        print(f"  threshold       : {obligation.threshold or '-'}")
        print(f"  timeline        : {obligation.timeline or '-'}")
        print(f"  required action : {obligation.required_action or '-'}")
        print(f"  responsible     : {obligation.responsible_party or '-'}")
        print(f"\nconfidence={answer.confidence:.2f}  "
              f"grounding={answer.grounding_score:.2f}  "
              f"latency={answer.latency_ms:.0f} ms  model={answer.model_name}")
    print(f"\n{answer.disclaimer}\n")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from ..evaluation.harness import EvalHarness, load_golden_set

    cfg = _bootstrap(args)
    golden = load_golden_set(cfg["paths"]["golden_set"])

    minimum = int(cfg.get_path("evaluation.golden_set_min_questions", 20))
    if len(golden) < minimum:
        print(f"ERROR: golden set has {len(golden)} questions, "
              f"AC-08 requires at least {minimum}.")
        return 1

    harness = EvalHarness(cfg, model_name=args.model, run_ragas=not args.no_ragas)
    report = harness.run(golden)
    paths = harness.write_reports(report)

    print("\n" + "=" * 78)
    print(f"EVALUATION SUMMARY - {report.model_name}")
    print("=" * 78)
    r = report.retrieval
    print(f"  questions             : {report.n_questions}")
    print(f"  Recall@5              : {r.recall_at_k.get('5', 0.0):.4f}")
    print(f"  Precision@5           : {r.precision_at_k.get('5', 0.0):.4f}")
    print(f"  MRR                   : {r.mrr:.4f}")
    print(f"  nDCG@10               : {r.ndcg_at_10:.4f}")
    print(f"  MAP                   : {r.map_score:.4f}")
    print(f"  abstention accuracy   : {report.abstention_accuracy:.4f}")
    print(f"  citation coverage     : {report.citation_coverage:.4f}")
    print(f"  mean latency (ms)     : {report.mean_latency_ms:.1f}")
    if report.ragas.computed:
        g = report.ragas
        print(f"  context_precision     : {_f(g.context_precision)}")
        print(f"  context_recall        : {_f(g.context_recall)}")
        print(f"  faithfulness          : {_f(g.faithfulness)}")
        print(f"  answer_relevancy      : {_f(g.answer_relevancy)}")
    else:
        print(f"  RAGAS                 : not computed ({report.ragas.error})")
    print(f"\n  failures              : {report.failure_counts}")
    print(f"  regression gate       : {'PASSED' if report.gate_passed else 'FAILED'}")
    for breach in report.gate_breaches:
        print(f"      - {breach}")
    print("\n  reports written:")
    for key, path in paths.items():
        print(f"      {key:9s} {path}")

    if args.strict and not report.gate_passed:
        return 1
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from ..evaluation.harness import load_golden_set
    from ..evaluation.model_comparison import compare_models

    cfg = _bootstrap(args)
    if not has_api_key():
        print("\nGOOGLE_API_KEY is required for the model comparison (AC-10).")
        return 2

    golden = load_golden_set(cfg["paths"]["golden_set"])
    models = args.models.split(",") if args.models else None
    comparison = compare_models(cfg, golden, models, run_ragas=not args.no_ragas)

    print("\n" + "=" * 78)
    print("MODEL COMPARISON")
    print("=" * 78)
    for name, score in comparison["scores"].items():
        marker = "  <-- selected" if name == comparison["winner"] else ""
        print(f"  {name:28s} score={score:.4f}{marker}")
    print(f"\n  reports/model_comparison.md")
    print(f"  reports/model_comparison.json")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    """Single documented command producing every committed artefact (NFR-02)."""
    cfg = _bootstrap(args)
    print("\n[1/4] Generating synthetic corpus ...")
    if cmd_corpus(args) != 0:
        return 1

    print("\n[2/4] Building indexes (chunk -> embed -> FAISS + BM25) ...")
    if cmd_ingest(args) != 0:
        return 1

    if not has_api_key():
        print("\n[3/4] GOOGLE_API_KEY not set. Skipping generation-dependent "
              "evaluation and model comparison.")
        print("      Retrieval-only smoke test instead:")
        args.question = "What is the reporting timeline for a suspicious transaction report?"
        args.top_k = 5
        return cmd_retrieve(args)

    print("\n[3/4] Running evaluation on the golden set ...")
    if cmd_eval(args) != 0 and args.strict:
        return 1

    print("\n[4/4] Comparing candidate models ...")
    return cmd_compare(args)


def cmd_ui(args: argparse.Namespace) -> int:
    import subprocess

    _bootstrap(args)
    app_path = Path(__file__).parent / "streamlit_app.py"
    print(f"Launching Streamlit UI: {app_path}")
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(app_path)]
    )


def _f(value: Optional[float]) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kyc-rag",
        description=(
            "KYC/AML Regulatory Compliance RAG Assistant. "
            "Run `python run.py all` for the full end-to-end pipeline."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--log-level", default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("corpus", help="Generate the synthetic corpus (>= 30 docs)")
    p.set_defaults(func=cmd_corpus)

    p = sub.add_parser("ingest", help="Chunk, embed and index the corpus")
    p.add_argument("--force", action="store_true",
                   help="Rebuild even if the corpus fingerprint is unchanged")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("retrieve", help="Retrieval only (no API key required)")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=None)
    p.set_defaults(func=cmd_retrieve)

    p = sub.add_parser("ask", help="Full RAG answer with clause-level citations")
    p.add_argument("question")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--model", default=None, help="Override the Gemini model")
    p.add_argument("--json", action="store_true", help="Emit the validated JSON object")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="Run the golden set and write reports")
    p.add_argument("--model", default=None)
    p.add_argument("--no-ragas", action="store_true", help="Skip LLM-judged metrics")
    p.add_argument("--strict", action="store_true",
                   help="Exit non-zero if the regression gate fails")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("compare", help="Compare >= 2 Gemini models (AC-10)")
    p.add_argument("--models", default=None, help="Comma-separated model names")
    p.add_argument("--no-ragas", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("all", help="corpus + ingest + eval + compare (NFR-02)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--models", default=None)
    p.add_argument("--no-ragas", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("ui", help="Launch the Streamlit UI")
    p.set_defaults(func=cmd_ui)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        return 1
    except Exception as exc:  # pragma: no cover
        log.exception("Command failed: %s", exc)
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
