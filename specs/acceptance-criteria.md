# Acceptance Criteria and Traceability Matrix

Every criterion below is stated in testable form and is referenced by at least
one automated test or golden-set entry (AC-Traceability Rule).

## Functional acceptance criteria

### AC-01 — Corpus ingestion is complete, persisted and idempotent
**Given** a synthetic corpus of at least 30 documents covering KYC regulation
analogues, AML regulation analogues, sanctions-screening guidance, internal
CDD/EDD policy, a red-flag typology catalogue, and suspicious-activity
procedures,
**when** `python run.py ingest` is executed,
**then** all documents are chunked, embedded and written to a persisted
in-process vector index and a persisted BM25 index,
**and** re-running the command over an unchanged corpus produces identical
chunk identifiers and does not duplicate any record.

*Evidence:* `tests/test_ac01_ingestion.py`, `data/corpus/MANIFEST.json`,
`data/index/ingest_state.json`

### AC-02 — Every answer carries a clause-level citation
**Given** a natural-language compliance question,
**when** the assistant returns a substantive answer,
**then** the answer includes at least one citation identifying both the source
document and the specific clause or section, in the form `DOC-ID#clause`,
**and** an answer with zero citations is structurally impossible — it is
converted to an abstention by the schema validator.

*Evidence:* `tests/test_ac02_citations.py`, golden items G-01, G-02, G-05,
G-07, G-10, G-25, `reports/sample_answers_*.md`

### AC-03 — Retrieval is hybrid and fused with RRF
**Given** a query,
**when** retrieval executes,
**then** both a BM25 lexical ranked list and a dense semantic ranked list are
produced,
**and** they are combined by Reciprocal Rank Fusion with a configurable `k`,
**and** a chunk ranked highly by both retrievers outranks a chunk ranked highly
by only one.

*Evidence:* `tests/test_ac03_hybrid_fusion.py` (verifies the RRF arithmetic to
1e-9), `src/kyc_rag/retrieval/fusion.py`

### AC-04 — Reranking is applied before the final top-K
**Given** a fused candidate pool,
**when** the final context is selected,
**then** a Sentence-Transformers CrossEncoder re-scores every candidate,
**and** the returned chunks are ordered by normalised rerank score,
**and** the number returned equals the configured `retrieval.reranker.top_k`.

*Evidence:* `tests/test_ac04_reranking.py`,
`src/kyc_rag/retrieval/reranker.py`

### AC-05 — The assistant abstains when evidence is insufficient
**Given** a question the corpus does not cover, or one requiring a determination
about a specific customer,
**when** the assistant is queried,
**then** it returns an explicit abstention with a stated reason and no
citations,
**and** it does not fabricate a threshold, deadline or clause reference.

*Evidence:* `tests/test_ac05_abstention.py`, golden items G-22 (GDPR), G-23
(Basel III), G-24 (individual customer determination),
`prompts.REFUSAL_EXAMPLE`

### AC-06 — Output is a validated structured object
**Given** any query,
**when** the assistant responds,
**then** the response validates against the `ComplianceAnswer` Pydantic model
containing: `answer`, `citations`, `obligation.applicable_rule`,
`obligation.threshold`, `obligation.timeline`, `obligation.required_action`,
`confidence`, `status` and `abstained`,
**and** `confidence` is bounded in [0.0, 1.0],
**and** unknown fields are rejected.

*Evidence:* `tests/test_ac06_structured_output.py`, `src/kyc_rag/schemas.py`

### AC-07 — Query transformation improves multi-part retrieval
**Given** a multi-part question,
**when** retrieval executes,
**then** the query is decomposed into sub-queries (or rewritten/expanded for
single-part questions),
**and** each variant is retrieved independently before fusion,
**and** the transformation runs deterministically without an LLM when no API key
is available.

*Evidence:* `tests/test_ac07_query_transform.py`, golden items G-13, G-21

### AC-08 — Golden set with a re-runnable scorer
**Given** a committed golden set of at least 20 questions with reference answers
and ground-truth clause citations,
**when** `python run.py eval` is executed,
**then** deterministic retrieval metrics (Hit@k, Recall@k, Precision@k, MRR,
nDCG@10, MAP) are computed in pure Python,
**and** re-running produces identical values for the same index.

*Evidence:* `tests/test_ac08_golden_set.py` (25 questions),
`data/golden/golden_set.json`, `src/kyc_rag/evaluation/metrics.py`

### AC-09 — RAGAS metrics committed as a report artefact
**Given** the golden set,
**when** evaluation runs with an API key present,
**then** `context_precision`, `context_recall`, `faithfulness` and
`answer_relevancy` are computed with Gemini as the judge,
**and** the results are written to `reports/` and committed,
**and** a missing key or an incompatible RAGAS version degrades that report
section gracefully rather than failing the run.

*Evidence:* `tests/test_ac09_ac10_reports.py`,
`src/kyc_rag/evaluation/ragas_eval.py`, `reports/metrics_report_*.md`

### AC-10 — At least two LLMs compared with a rationale
**Given** at least two candidate Gemini models,
**when** `python run.py compare` is executed,
**then** both are evaluated on the identical golden set with an identical
retrieval configuration,
**and** a weighted selection score is computed from committed metrics,
**and** a written rationale is produced at `reports/model_comparison.md`.

*Evidence:* `tests/test_ac09_ac10_reports.py`,
`src/kyc_rag/evaluation/model_comparison.py`

---

## Non-functional requirements

| ID | Requirement | Evidence |
|---|---|---|
| NFR-01 | No secrets committed; `.env.example` documents required variables | `.gitignore`, `.env.example`, `test_nfr01_*` |
| NFR-02 | Single documented command runs the pipeline end to end | `run.py all`, `README.md`, `test_nfr02_*` |
| NFR-03 | Synthetic PII is masked and never logged in plaintext | `logging_utils.mask_pii`, `test_nfr03_*` |
| NFR-04 | Retrieval parameters externalised to config | `config/config.yaml`, `test_nfr04_*` |
| NFR-05 | Provider calls retry with backoff and fail gracefully | `generation/llm.py`, `test_nfr05_*` |
| NFR-06 | Every quality claim is reproducible | seeds, `RunFingerprint`, committed reports, `test_nfr06_*` |
| NFR-07 | Concept-level cost and latency note | `docs/cost-latency.md`, `test_nfr07_*` |
| NFR-08 | Basic logging; no answer without provenance | `RunLogger`, schema validator, `test_nfr08_*` |

## Traceability matrix

| AC | Automated test | Golden entries |
|---|---|---|
| AC-01 | `test_ac01_ingestion.py` (6 tests) | — |
| AC-02 | `test_ac02_citations.py` (4 tests) | G-01, G-02, G-05, G-07, G-08, G-10, G-12, G-14, G-15, G-16, G-18, G-19, G-20, G-25 |
| AC-03 | `test_ac03_hybrid_fusion.py` (6 tests) | G-03, G-04, G-06, G-09, G-11, G-15, G-18, G-21 |
| AC-04 | `test_ac04_reranking.py` (5 tests) | G-02, G-06, G-09, G-12, G-17, G-21 |
| AC-05 | `test_ac05_abstention.py` (6 tests) | G-22, G-23, G-24 |
| AC-06 | `test_ac06_structured_output.py` (8 tests) | G-01..G-08, G-10, G-11, G-14, G-16, G-17, G-19, G-20, G-25 |
| AC-07 | `test_ac07_query_transform.py` (7 tests) | G-13, G-21 |
| AC-08 | `test_ac08_golden_set.py` (7 tests) | all 25 |
| AC-09 | `test_ac09_ac10_reports.py` (4 tests) | G-01, G-08 |
| AC-10 | `test_ac09_ac10_reports.py` (3 tests) | all 25, run twice |

## Good-to-have features implemented

| Feature | Implementation |
|---|---|
| Agentic / corrective retrieval with adaptive fallback | `retrieval/pipeline.py` — widened second pass when the best rerank score falls below `corrective.retry_threshold` |
| Obligation routing (KYC / AML / sanctions) | `retrieval/query_transform.route_obligation` + soft score boost in `fusion.apply_routing_boost` |
| Retrieval-regression gate on thresholds | `evaluation/harness.check_regression_gate`; `python run.py eval --strict` exits non-zero on breach |
| Lightweight UI with citation highlighting | `app/streamlit_app.py` |
