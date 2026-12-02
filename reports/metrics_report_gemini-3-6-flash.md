# RAG Evaluation Report - `gemini-3.6-flash`

- Run id: `20260829T092301Z`
- Timestamp: 2026-08-29T09:32:06.629626+00:00
- Questions: 25
- Regression gate: **PASSED**

## Run fingerprint (reproducibility)

| Setting | Value |
|---|---|
| chunker_version | `1.2` |
| embedding_model | `BAAI/bge-small-en-v1.5` |
| reranker_model | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| llm_model | `gemini-3.6-flash` |
| fusion_method | `rrf` |
| rrf_k | `60` |
| top_k | `5` |
| seed | `42` |

## Deterministic retrieval metrics

Computed in pure Python from committed ground truth. No model judgment.
Scored over 23 questions with non-empty ground truth (out-of-scope abstention cases are excluded and scored separately).

| k | Hit@k | Recall@k | Precision@k |
|---:|---:|---:|---:|
| 1 | 0.7391 | 0.4928 | 0.7391 |
| 3 | 0.9130 | 0.7826 | 0.4638 |
| 5 | 0.9565 | 0.8261 | 0.2957 |
| 10 | 0.9565 | 0.8261 | 0.1478 |

| Metric | Value |
|---|---:|
| MRR | 0.8370 |
| nDCG@10 | 0.7946 |
| MAP | 0.7488 |
| Abstention accuracy | 0.9600 |
| Citation coverage | 1.0000 |
| Mean latency (ms) | 8929.7 |

## RAGAS metrics

Judge LLM: Gemini. LLM-judged and therefore not bit-for-bit reproducible; the deterministic table above is the reproducible layer.

| Metric | Value | Measures |
|---|---:|---|
| context_precision | 0.8804 | Retrieval - rank-weighted relevance of contexts |
| context_recall | 0.9762 | Retrieval - coverage of the reference answer |
| faithfulness | 0.9688 | Generation - claims entailed by the context |
| answer_relevancy | 0.8355 | Generation - answer addresses the question |

## Failure distribution

| Category | Count |
|---|---:|
| `none` | 24 |
| `abstention_failure` | 1 |
| `retrieval_failure` | 0 |
| `grounding_failure` | 0 |
| `synthesis_failure` | 0 |
| `over_answer_failure` | 0 |
| `schema_failure` | 0 |

## Regression gate

All configured thresholds met.

## Per-question results

| ID | AC | Abstain (exp/act) | Hit@5 | Recall@5 | RR | Cite prec. | Failure |
|---|---|---|---:|---:|---:|---:|---|
| G-01 | AC-02, AC-06, AC-09 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-02 | AC-02, AC-04, AC-06 | N/N | 1 | 0.50 | 0.50 | 0.67 | `none` |
| G-03 | AC-03, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-04 | AC-03, AC-06 | N/N | 1 | 1.00 | 1.00 | 0.50 | `none` |
| G-05 | AC-02, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-06 | AC-03, AC-04 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-07 | AC-02, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-08 | AC-02, AC-09 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-09 | AC-03, AC-04 | N/N | 1 | 0.67 | 1.00 | 0.50 | `none` |
| G-10 | AC-02, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-11 | AC-03, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-12 | AC-02, AC-04 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-13 | AC-07, AC-02 | N/N | 1 | 1.00 | 0.50 | 1.00 | `none` |
| G-14 | AC-02, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-15 | AC-02, AC-03 | N/N | 1 | 1.00 | 1.00 | 0.67 | `none` |
| G-16 | AC-02, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-17 | AC-04, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |
| G-18 | AC-02, AC-03 | N/N | 1 | 0.50 | 1.00 | 1.00 | `none` |
| G-19 | AC-02, AC-06 | N/N | 1 | 0.50 | 0.50 | 1.00 | `none` |
| G-20 | AC-02, AC-06 | N/N | 1 | 0.50 | 0.25 | 1.00 | `none` |
| G-21 | AC-07, AC-03, AC-04 | N/Y | 1 | 0.33 | 0.50 | 0.00 | `abstention_failure` |
| G-22 | AC-05 | Y/Y | 0 | 1.00 | 0.00 | 0.00 | `none` |
| G-23 | AC-05 | Y/Y | 0 | 1.00 | 0.00 | 0.00 | `none` |
| G-24 | AC-05 | Y/Y | 0 | 0.00 | 0.00 | 0.00 | `none` |
| G-25 | AC-02, AC-06 | N/N | 1 | 1.00 | 1.00 | 1.00 | `none` |

---

Regenerate with: `python run.py eval`
