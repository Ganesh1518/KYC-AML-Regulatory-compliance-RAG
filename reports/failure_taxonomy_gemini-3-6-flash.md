# Failure Taxonomy Analysis

Model: `gemini-3.6-flash`  |  Questions: 25  |  Passed: 24 (96.0%)

Failures are classified into exactly one category by deterministic rules over committed artefacts. See `src/kyc_rag/evaluation/failure_taxonomy.py` for the decision procedure.

## Distribution

| Category | Count | Share | Subsystem to fix |
|---|---:|---:|---|
| `none` | 24 | 96.0% | - |
| `abstention_failure` | 1 | 4.0% | Policy (abstention threshold too high) |
| `retrieval_failure` | 0 | 0.0% | Retrieval (chunking, embeddings, hybrid weights, top-K) |
| `grounding_failure` | 0 | 0.0% | Generation (grounding prompt, citation validation) |
| `synthesis_failure` | 0 | 0.0% | Generation (extraction prompt, chunk boundaries, model choice) |
| `over_answer_failure` | 0 | 0.0% | Policy (abstention threshold too low) |
| `schema_failure` | 0 | 0.0% | Contract (output schema, parser, retries) |

## Failing questions

| ID | AC | Category | Note |
|---|---|---|---|
| G-21 | AC-07, AC-03, AC-04 | `abstention_failure` | Correct evidence was retrieved into the context but the system still refused. Threshold is too conservative. |

## Interpretation

- Retrieval-attributable failures: **0**
- Generation-attributable failures: **0**
- Policy-attributable failures: **1**

Where retrieval failures dominate, the correct response is to change chunking, the embedding model, the hybrid weighting or top-K. Prompt engineering cannot recover evidence that was never placed in the context. Where grounding or synthesis failures dominate, retrieval is already sufficient and effort should go to the generation prompt, the citation guardrail or a stronger generator model.
