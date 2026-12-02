# Cost and Latency Note

NFR-07 requires a concept-level cost and latency note. Absolute figures depend
on hardware and on current provider pricing; the *structure* of the cost is what
is stable and is what this note documents. Measured figures for a specific run
are written to `reports/model_comparison.md` by `python run.py compare`.

## 1. Where the time goes

| Stage | Runs at | Complexity | Typical share of query latency |
|---|---|---|---|
| Query transformation (rules) | Query | O(1) | negligible |
| Query transformation (LLM path) | Query | 1 LLM call | material when enabled |
| Query embedding | Query | 1 forward pass | small |
| Dense search (FAISS FlatIP) | Query | O(N x d) | negligible at N ~ 400 |
| BM25 search | Query | O(query terms x postings) | negligible |
| RRF fusion | Query | O(candidates) | negligible |
| Cross-encoder rerank | Query | **20 forward passes** | dominant non-LLM cost |
| Generation | Query | 1 LLM call | dominant overall |
| Chunk embedding | Ingest only | ~400 forward passes | one-off |

## 2. Why the architecture is two-stage

A cross-encoder scores a `(query, passage)` pair jointly and is materially more
accurate than a bi-encoder. Applying it to the whole corpus would require one
forward pass per chunk per query:

```
Full cross-encoder over the corpus:   400 forward passes per query
Two-stage (retrieve 20, then rerank):  20 forward passes per query
Reduction:                             20x
```

At production scale the argument becomes decisive rather than merely
convenient. For a 100,000-chunk corpus:

```
Full cross-encoder:  100,000 forward passes per query   (seconds to minutes)
Two-stage:                20 forward passes per query   (unchanged)
Reduction:             5,000x
```

The bi-encoder stage is cheap and recall-oriented; the cross-encoder stage is
expensive and precision-oriented; and critically, **the cross-encoder cost does
not grow with corpus size**. This is why `fused_top_k = 20` and
`reranker.top_k = 5` are the two most important latency knobs in
`config.yaml`.

## 3. Token cost per query

Estimated with the ~4-characters-per-token heuristic implemented in
`GeminiLLM.estimate_tokens`.

| Component | Approx. tokens |
|---|---:|
| System prompt | ~450 |
| Output contract | ~300 |
| Context: 5 chunks x parent section (~350 tokens each) | ~1,750 |
| Question | ~30 |
| **Prompt subtotal** | **~2,530** |
| Completion (structured JSON answer) | ~350 |
| **Total per answered query** | **~2,880** |

Two design decisions visibly reduce this:

- **Abstention before generation.** When the best normalised rerank score is
  below `abstention_threshold = 0.30`, the pipeline abstains *without calling
  the LLM at all*. An out-of-scope query costs zero generation tokens. On a
  golden set with 3 of 25 abstention cases, that is a 12% reduction in LLM calls
  from a guardrail whose primary purpose was safety.
- **`top_k = 5` rather than 10.** Halving the retrieved chunk count roughly
  halves the context block, the dominant term in the prompt. Doubling top-K
  would add ~1,750 prompt tokens per query for a recall gain that the harness
  can measure — which is exactly the trade the ablation table is for.

## 4. Full evaluation run

```
25 golden questions
  x 2 LLM calls per question (query transformation + generation)
  = 50 calls for one model evaluation

+ RAGAS: 4 metrics x ~25 rows, each requiring 1-3 judge calls
  = roughly 150-300 additional judge calls

x 2 candidate models for `python run.py compare`
```

The RAGAS judge, not the assistant itself, dominates the cost of a full
evaluation run. `python run.py eval --no-ragas` skips it entirely and still
produces the complete deterministic metric set, which is the appropriate mode
for rapid retrieval iteration.

## 5. One-off ingestion cost

```
32 documents -> ~400 chunks
~400 embedding forward passes (bge-small, 33M params, batch size 32)
Zero LLM calls. Zero network cost. Runs entirely locally.
```

Ingestion is idempotent: a re-run over an unchanged corpus compares a SHA-256
fingerprint and skips re-embedding entirely, so iterating on retrieval
parameters that do not affect chunking costs nothing.

## 6. Scaling profile

| Corpus size | Dense search | BM25 | Rerank | Generation |
|---|---|---|---|---|
| 400 chunks (this project) | negligible | negligible | 20 passes | 1 call |
| 100,000 chunks | still fast; consider HNSW | still fast | 20 passes | 1 call |
| 10,000,000 chunks | requires ANN (HNSW/IVF) | requires a sharded index | 20 passes | 1 call |

Only the first-stage retrieval scales with corpus size. `IndexFlatIP` is exact
and appropriate here precisely because 400 chunks is far below the point where
an approximate index earns its recall loss. That threshold is conventionally
around 10^5-10^6 vectors, and moving to it is a `vector_store.index_type`
configuration change, not a rewrite.
