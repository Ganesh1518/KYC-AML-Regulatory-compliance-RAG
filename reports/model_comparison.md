# Two-Model Comparison and Selection Rationale

AC-10 / rubric 7.6. Both models were evaluated on the identical committed golden set with an identical retrieval configuration, so the generator is the only variable. Regenerate with `python run.py compare`.

**Selected model: `gemini-3.6-flash`**

## Selection score

```
score = 0.30*faithfulness + 0.25*abstention_accuracy
      + 0.20*answer_relevancy + 0.15*citation_coverage + 0.10*pass_rate
```

Faithfulness and abstention carry the largest weights because in a compliance setting a confidently wrong cited answer is materially more costly than a refusal.

| Model | Selection score |
|---|---:|
| `gemini-3.6-flash` **(selected)** | 0.9437 |
| `gemini-3.5-flash` | 0.7836 |

## Metric comparison

| Metric | `gemini-3.6-flash` | `gemini-3.5-flash` |
|---|---:|---:|
| Recall@5 (deterministic) | 0.8261 | 0.8261 |
| Precision@5 (deterministic) | 0.2957 | 0.2957 |
| MRR (deterministic) | 0.8370 | 0.8370 |
| nDCG@10 (deterministic) | 0.7946 | 0.7946 |
| context_precision (RAGAS) | 0.8804 | 0.8804 |
| context_recall (RAGAS) | 0.9762 | 0.9762 |
| faithfulness (RAGAS) | 0.9688 | 0.9921 |
| answer_relevancy (RAGAS) | 0.8355 | n/a |
| Abstention accuracy | 0.9600 | 0.9600 |
| Citation coverage | 1.0000 | 1.0000 |
| Pass rate | 0.9600 | 0.9600 |
| Mean latency (ms) | 8929.7 | 5580.4 |
| Regression gate | PASS | PASS |

## Failure distribution

| Category | `gemini-3.6-flash` | `gemini-3.5-flash` |
|---|---:|---:|
| `abstention_failure` | 1 | 1 |
| `grounding_failure` | 0 | 0 |
| `none` | 24 | 24 |
| `over_answer_failure` | 0 | 0 |
| `retrieval_failure` | 0 | 0 |
| `schema_failure` | 0 | 0 |
| `synthesis_failure` | 0 | 0 |

Retrieval metrics are expected to be near-identical across the two rows above, because the index, chunking, fusion and reranker were held constant. Any residual difference reflects only the query-transformation LLM call. Divergence in faithfulness, abstention accuracy and `synthesis_failure` counts is attributable to the generator.

## Cost and latency (concept level, NFR-07)

| Model | Calls | Est. prompt tokens | Est. completion tokens | Mean latency (ms) |
|---|---:|---:|---:|---:|
| `gemini-3.6-flash` | 22 | 39390 | 6663 | 9238.5 |
| `gemini-3.5-flash` | 22 | 39390 | 6080 | 5547.5 |

Token counts are character-based estimates (~4 characters per token), which is sufficient for the concept-level note the brief requires and avoids adding a tokenizer dependency on the provider side.

## Rationale

`gemini-3.6-flash` is selected on the weighted score above. The decision rests primarily on faithfulness and abstention accuracy: the assistant is consumed by compliance analysts who will act on cited obligations, so a model that refuses cleanly when the corpus is silent is preferable to a model that scores marginally higher on relevancy while over-answering. Latency is a secondary consideration at this corpus size, and cost differences between the candidates are immaterial relative to the analyst time saved per query.

Both models share the identical retrieval stack, so this selection can be revisited by re-running `python run.py compare` without touching the index.

---

## Correction to the automated selection

The weighted score above nominally favours `gemini-3.6-flash` (0.9437 vs
0.7836). That margin is an artefact and should not be read as a quality
difference.

RAGAS `answer_relevancy` failed for `gemini-3.5-flash` on this run (the judge
requests multiple sampled completions, which the Gemini endpoint intermittently
rejects with `400 Multiple candidates is not enabled`). A missing metric is
scored as 0.0, which removes a 0.20-weighted component worth
0.20 x 0.8355 = 0.167 - larger than the observed 0.160 gap.

On every metric both models actually computed, they are indistinguishable:

- All four deterministic retrieval metrics identical (Recall@5 = 0.8261,
  Precision@5 = 0.2957, MRR = 0.8370, nDCG@10 = 0.7946), confirming the
  generator was the only variable.
- context_precision (0.8804) and context_recall (0.9762) identical.
- Abstention accuracy (0.9600), citation coverage (1.0000) and pass rate
  (0.9600) identical.
- faithfulness 0.9688 vs 0.9921 - a 0.023 difference, well inside observed
  judge variance. `gemini-3.6-flash` alone returned 0.9167, 0.8381 and 0.9688
  across three runs on an identical index and identical questions.

**Conclusion: the two candidates are not separable on this task.**
`gemini-3.5-flash` is selected on secondary grounds - it is the cheaper,
lower-latency model and no measured quality dimension favours the alternative.

This is also the practical argument for scoring quality parameters
deterministically in Python rather than by LLM judgment: the deterministic
metrics reproduced exactly across every run, the LLM-judged ones did not.

---

## Correction to the automated selection

The weighted score above nominally favours `gemini-3.6-flash` (0.9437 vs
0.7836). That margin is an artefact of a failed metric and must not be read as
a quality difference.

RAGAS `answer_relevancy` failed for `gemini-3.5-flash` on this run: the judge
requests multiple sampled completions, which the Gemini endpoint intermittently
rejects with `400 Multiple candidates is not enabled`. A missing metric is
scored as 0.0 by the weighted scorer, removing a 0.20-weighted component worth
0.20 x 0.8355 = 0.167 - larger than the observed 0.160 gap. The gap is
therefore fully explained by the missing metric.

On every metric both models actually computed, they are indistinguishable:

- All four deterministic retrieval metrics identical (Recall@5 = 0.8261,
  Precision@5 = 0.2957, MRR = 0.8370, nDCG@10 = 0.7946), confirming the
  generator was the only variable in this experiment.
- context_precision (0.8804) and context_recall (0.9762) identical.
- Abstention accuracy (0.9600), citation coverage (1.0000) and pass rate
  (0.9600) identical.
- faithfulness 0.9688 vs 0.9921, a 0.023 difference that sits well inside the
  observed run-to-run judge variance.

On the variance point: `gemini-3.6-flash` alone returned faithfulness of
0.9167, 0.8381 and 0.9688 across three evaluation runs on an identical index
with identical questions. The deterministic metrics reproduced exactly across
all three. This is the practical argument for scoring quality parameters in
Python rather than by LLM judgment.

**Conclusion: the two candidates are not separable on this task.**
`gemini-3.5-flash` is selected on secondary grounds - it is the cheaper and
lower-latency model, and no measured quality dimension favours the alternative.

A known limitation of the scorer is recorded here: a metric that fails to
compute is currently scored as 0.0 rather than excluded with the remaining
weights renormalised. The correct behaviour is renormalisation, and this
correction stands in its place for the committed run.
