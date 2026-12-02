# Embedding Model Selection

Implementation: `src/kyc_rag/ingest/embedder.py`
Configuration: `config/config.yaml` -> `embeddings:`

## 1. Selection criteria

The approved stack permits any Sentence-Transformers model (BGE / E5 / MiniLM
families). Five criteria drove the choice, in priority order:

1. **Retrieval quality on short factual passages.** The indexed unit is a
   40-200 token clause and the query is a short factual question. MTEB's
   Retrieval sub-benchmark is the relevant signal; the STS average is not.
2. **Sequence length >= our chunk budget.** `max_tokens = 400` must fit inside
   the model's `max_seq_length` with the contextual header, or content is
   silently truncated with no error.
3. **CPU-viability on a locked-down corporate laptop.** The company Windows
   machine may have no GPU and restricted RAM. Ingestion of ~400 chunks must
   complete in well under a minute.
4. **Dimensionality vs index cost.** Index size scales linearly with dimension.
5. **Licence.** Must be open-source and locally runnable, with no data leaving
   the machine at embedding time.

## 2. Candidates considered

| Model | Dim | Max seq | Params | MTEB Retrieval band | CPU speed | Verdict |
|---|---:|---:|---:|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256 | 22M | Lower | Fastest | Rejected — 256-token limit truncates our 400-token budget |
| `BAAI/bge-small-en-v1.5` | 384 | 512 | 33M | Strong for size | Fast | **Selected** |
| `BAAI/bge-base-en-v1.5` | 768 | 512 | 109M | Higher | ~3x slower | Documented upgrade path |
| `BAAI/bge-large-en-v1.5` | 1024 | 512 | 335M | Highest of family | ~10x slower | Rejected — cost/benefit poor at this corpus size |
| `intfloat/e5-base-v2` | 768 | 512 | 109M | Comparable to bge-base | ~3x slower | Viable alternative, same trade-off as bge-base |

MTEB leaderboard positions shift continuously; the *band* rather than an exact
rank is what the decision rests on, and the exact numbers are not reproduced
here because they would be stale by the time this is read. What is stable and
decision-relevant is the ordering within the BGE family and the fact that
MiniLM-L6-v2's 256-token ceiling is disqualifying for a 400-token chunk budget.

## 3. Decision: `BAAI/bge-small-en-v1.5`

**Criterion 2 eliminates MiniLM outright.** A 256-token limit against a
400-token chunk budget means ~36% of the longest chunks are discarded *silently*
— no exception, no warning, just missing content. That is the worst possible
failure mode because it is invisible.

**Criteria 3 and 4 decide between bge-small and bge-base.** bge-base is
measurably stronger on MTEB Retrieval, but:

- 768 vs 384 dimensions **doubles** the index memory. At ~400 chunks this is
  trivial in absolute terms (see below), but the ratio is what would matter at
  production scale.
- Encoding is roughly 3x slower on CPU. On the target hardware — a corporate
  Windows laptop with no GPU — this is the binding constraint on iteration
  speed, and this project is expected to be re-ingested repeatedly during
  ablation.

Concrete index arithmetic for this corpus (~400 chunks, float32):

```
bge-small:  400 x 384 x 4 bytes  =   614,400 bytes  =  0.59 MB
bge-base:   400 x 768 x 4 bytes  = 1,228,800 bytes  =  1.17 MB
```

Both are negligible. The deciding factor is therefore **encoding latency on
CPU**, not memory, and bge-small wins.

**The upgrade path is a one-line change**, which is the point of externalising
it:

```yaml
embeddings:
  model_name: BAAI/bge-base-en-v1.5
  dimension: 768
```

followed by `python run.py ingest --force && python run.py eval`. If Recall@5 or
`context_recall` improves materially, the trade is worth taking. The harness
makes that an empirical question rather than an argument.

## 4. Two implementation details that materially affect quality

### 4.1 Asymmetric instruction prefixes

BGE is trained with an asymmetric objective: queries carry an instruction
prefix, passages do not.

```yaml
query_instruction: "Represent this sentence for searching relevant passages: "
passage_instruction: ""
```

Omitting the query prefix costs several points of retrieval quality silently —
the system still works, just worse. The E5 family uses different prefixes
(`"query: "` / `"passage: "`), which is why these are configuration values
rather than constants: switching model family requires switching prefixes, and
a hard-coded BGE prefix applied to an E5 model would degrade it.

### 4.2 L2 normalisation

`normalize: true` produces unit-norm vectors. For unit vectors,

```
inner_product(a, b) = cosine_similarity(a, b)
```

so FAISS `IndexFlatIP` computes exact cosine similarity with no separate
normalisation step at query time, and scores land in a stable, interpretable
`[-1, 1]` range that thresholds can be defined against.

## 5. Why a bi-encoder here at all

The embedding model is a **bi-encoder**: query and passage are encoded
independently, so passage vectors can be precomputed once at ingest and search
is a single index lookup. That is what makes retrieval fast enough to run over
the whole corpus.

The price is that the passage vector never sees the query, so it must be a
lossy summary that works for all possible future queries. That imprecision is
recovered in the second stage by a **cross-encoder** reranker, which does see
the pair jointly. See `docs/cost-latency.md` for the cost arithmetic that makes
this two-stage split necessary rather than merely conventional.

## 6. What is *not* claimed

No claim is made that bge-small is the best available embedding model. The claim
is narrower and defensible: given a 400-token chunk budget, a CPU-only target
machine, and a ~400-chunk corpus, bge-small-en-v1.5 sits at the right point on
the quality/latency curve, and the configuration makes moving along that curve a
single-line, empirically-verifiable change.
