# Failure Taxonomy

Implementation: `src/kyc_rag/evaluation/failure_taxonomy.py`
Generated evidence: `reports/failure_taxonomy_<model>.md`

## Why a taxonomy rather than an accuracy number

A single end-to-end score tells you the system is wrong. It does not tell you
*which subsystem* is wrong, and the three principal failure modes have
completely disjoint fixes. Optimising a prompt to fix a retrieval failure is
wasted work: no prompt can use evidence that was never placed in the context.

## The six categories

Let `G` = ground-truth citation ids, `R` = citation ids actually retrieved into
the context, `A` = citation ids the answer cited.

| # | Category | Detection rule | Subsystem to fix |
|---|---|---|---|
| 1 | `schema_failure` | Structured output failed Pydantic validation | Output contract, parser, retry policy |
| 2 | `abstention_failure` | Abstained but should have answered, **and** `R ∩ G ≠ ∅` | Policy: `abstention_threshold` too high |
| 3 | `over_answer_failure` | Answered but should have abstained | Policy: `abstention_threshold` too low; strengthen the insufficiency instruction |
| 4 | `retrieval_failure` | `R ∩ G = ∅` | Retrieval: chunking, embedding model, hybrid weights, top-K, query transformation |
| 5 | `grounding_failure` | `R ∩ G ≠ ∅` but `A ∩ G = ∅` | Generation: grounding prompt, citation validation, rerank order |
| 6 | `synthesis_failure` | `R ∩ G ≠ ∅` and `A ∩ G ≠ ∅` but the expected threshold/timeline is absent from the answer | Generation: extraction prompt, chunk boundaries splitting a number from its unit, generator model capability |

Rules are evaluated in the order above and the first match wins, so every failed
question receives exactly one label and the counts sum to the question total.

## The distinction that matters most

**Category 2 versus category 4 look identical from the outside.** Both present
as "the system refused a question it should have answered." They have opposite
fixes:

- If `R ∩ G ≠ ∅`, the correct evidence *was* in the context and the system still
  refused. The abstention threshold is too conservative. Lower it.
- If `R ∩ G = ∅`, the refusal was **correct behaviour given the evidence
  available**. The real defect is upstream in retrieval. Lowering the threshold
  here would convert a safe refusal into a confident wrong answer — strictly
  worse.

Distinguishing these requires logging what was retrieved, not merely what was
answered, which is why `EvalRecord` carries `retrieved_citation_ids` separately
from `answer_citation_ids`.

## Severity ordering for this domain

1. **`over_answer_failure` — most severe.** A confident, cited, wrong answer on
   a filing deadline or a threshold will be acted on. This is the failure the
   whole guardrail stack exists to prevent, and it is weighted accordingly in
   the model-selection score.
2. **`synthesis_failure`** — right clause, wrong number extracted from it.
   Equally actionable and equally wrong, but easier to detect because the
   citation is checkable.
3. **`grounding_failure`** — cites the wrong clause. Detectable by a reader who
   follows the citation.
4. **`retrieval_failure`** — usually surfaces as an abstention, which is safe.
5. **`abstention_failure`** — costs one analyst lookup. Least severe.

This ordering is why the system is deliberately tuned toward abstention: it
converts severe failures into mild ones.

## How to act on the report

Read the distribution table in `reports/failure_taxonomy_<model>.md`:

- **Retrieval failures dominate** -> change chunking, the embedding model, the
  hybrid weighting, `fused_top_k`, or query transformation. Re-run
  `python run.py ingest --force && python run.py eval`.
- **Grounding or synthesis failures dominate** -> retrieval is already
  sufficient. Change the generation prompt, the citation guardrail, or the
  generator model. Re-run `python run.py eval` only; no re-ingestion needed.
- **Policy failures dominate** -> tune `abstention_threshold` and
  `min_confidence` in `config.yaml`. Note the direction: `abstention_failure`
  means lower it, `over_answer_failure` means raise it.
