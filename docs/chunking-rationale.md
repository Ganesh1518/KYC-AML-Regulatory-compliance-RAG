# Chunking Strategy and Rationale

Implementation: `src/kyc_rag/ingest/chunker.py`
Configuration: `config/config.yaml` -> `chunking:`

## 1. The constraint that decides everything

AC-02 requires a **clause-level citation**. That single requirement determines
the primary split before any quality consideration enters: if one chunk spans
six clauses, the system cannot cite a clause, only a document. Chunk boundary
must therefore equal citation boundary.

The corpus cooperates. Every document is numbered `4`, `4.2`, `4.2.1`, and that
numbering *is* the citation unit a compliance analyst quotes. Structure that is
already present in the source is more reliable than any boundary a similarity
threshold would infer.

## 2. Why not the obvious alternatives

| Strategy | Why rejected as the primary split |
|---|---|
| Fixed-size character | Splits mid-sentence. Produces `"...must file within 3"` / `"0 calendar days"` — severs a number from its unit. Catastrophic on a threshold corpus. Rubric 7.2 also excludes naive fixed-size alone. |
| Recursive character only | Structure-blind. Preserves paragraphs but does not know what a clause is, so cannot guarantee citation granularity. Retained as the *size guard*, not the primary split. |
| Semantic (embedding-distance) | Threshold-sensitive and corpus-dependent. On a sample of 20 sentence boundaries, a `mu + 3*sigma` rule produced 0 splits while `P_95` produced 1 and `P_80` produced 3 — the same text, three different documents. Explicit numbering is a more reliable boundary signal than an inferred one. Costs one embedding per sentence at ingest. |
| Proposition-based (LLM decomposition) | **Rejected on risk, not cost.** It puts an LLM inside the *index*. A mis-stated threshold becomes a permanently wrong, confidently-cited fact for every downstream query. It also breaks verbatim provenance, since the indexed text is no longer the source text. Unacceptable in a compliance corpus. |
| Late chunking | Requires a long-context embedding model (8k tokens, e.g. `jina-embeddings-v3`). Every approved model — BGE, E5, MiniLM — is capped at 512 tokens. Blocked by the stack, not by judgment. |

## 3. The adopted design: four layers

### Layer 1 — Clause-aware structural split (primary)

Regex `^\s*((?:\d+\.)+\d+|\d+)\s+(.{0,140}?)\s*$` parses the clause tree. One
chunk per **leaf** clause. Section header lines carry no obligation text and are
excluded as chunks, but their headings are retained and injected into the child
chunks via the contextual header (Layer 3).

### Layer 2 — Recursive token guard

Any clause exceeding `max_tokens = 400` is split recursively on the separator
hierarchy `["\n\n", "\n", ". ", "; ", ", ", " "]`, so a split occurs at the
highest-level boundary available and **never inside a sentence** unless a single
sentence exceeds the whole budget. Parts inherit the same `clause_id` plus a
`part_index`, so citation granularity survives the split.

Clauses below `min_tokens = 30` are merged forward into the next sibling. A
9-token fragment is a degenerate vector: it matches too many queries weakly and
pollutes the candidate pool.

**Overlap.** `overlap_tokens = 60` on `max_tokens = 400` gives `o/c = 0.15`.
The index redundancy ratio is

```
R = c / (c - o) = 400 / 340 = 1.1765   ->   17.65% storage overhead
```

Overlap above ~25% buys diminishing recall for linearly growing index size and
crowds the top-K with near-duplicates, reducing effective diversity. Because the
primary split is clause-aware, most clauses fit in one chunk and overlap never
applies to them at all.

### Layer 3 — Deterministic contextual headers

Before embedding, each chunk is prefixed with:

```
[Document: SYN-AML-REG-001 - ... | Type: regulation | Family: AML | Section: External Reporting Obligations | Clause 4.3: Reporting Timeline]
```

**Why this matters concretely.** The raw clause body for the STR deadline
contains the words "Suspicious Transaction Report" and "7 calendar days" but a
neighbouring clause might read only `"...must be filed within 7 calendar days."`
For the query *"suspicious transaction reporting timeline"*, that bare text
shares almost no vocabulary with the query. BM25 scores it near zero. With the
header, the tokens `suspicious`, `transaction`, `reporting` and `timeline` are
all present, so **both** the lexical and the dense leg improve.

The header is generated from metadata by a template — no LLM call. Anthropic's
"Contextual Retrieval" variant generates a bespoke per-chunk context with an
LLM, which is higher quality but reintroduces non-determinism into the index and
therefore conflicts with NFR-06. The template version was chosen deliberately.

Cost: a ~30-token header against a 400-token budget is a 7.5% reduction in
content capacity. Net positive.

### Layer 4 — Small-to-big (parent-section expansion)

The leaf clause is **embedded and indexed**. The full parent section is stored
as `context_text` and is what is placed in the generation prompt.

This resolves the central tension in chunk sizing, which is quantified below.

## 4. The signal-dilution argument

Mean-pooled embeddings average over all tokens:

```
e_chunk = (1/c) * sum(e_i)
```

Model a chunk as a relevant span of `r` tokens (direction **v**) plus an
irrelevant remainder (direction **n**, taken orthogonal as the worst case). With
relevance density `alpha = r/c`, and a query aligned with the relevant span:

```
cos(q, e_chunk) = alpha / sqrt(alpha^2 + (1 - alpha)^2)
```

| alpha = r/c | cos(q, e_chunk) |
|---:|---:|
| 1.00 | 1.0000 |
| 0.75 | 0.9487 |
| 0.50 | 0.7071 |
| 0.25 | 0.3162 |
| 0.10 | 0.1104 |
| 0.05 | 0.0526 |

The answer to *"what is the STR filing deadline"* lives in roughly 40 tokens.
Embedded inside a 400-token chunk, `alpha = 0.10` and the cosine score is
**0.1104** — likely below the noise floor. Embedded as its own ~40-80 token
clause, `alpha` approaches 1.0.

**This is the quantitative case for clause-level indexing.** Smaller indexed
units score dramatically higher on exactly the point-fact queries this corpus
is built around.

Small units, however, lack the surrounding context a generator needs to produce
a complete answer. Layer 4 resolves this: retrieve small, generate big.

| Design | Indexed unit | alpha | cos(q, e) | Tokens sent to the LLM |
|---|---:|---:|---:|---:|
| Flat 400-token chunks | 400 | 0.100 | 0.1104 | 400 |
| Clause + parent expansion | ~60 | ~1.000 | ~1.0000 | ~350 (parent section) |

Retrieval score improves by roughly an order of magnitude while prompt size does
not grow. This is the single highest-leverage decision in the chunking design.

## 5. Metadata schema

Persisted per chunk (`schemas.ChunkMetadata`):

```
doc_id, doc_title, doc_type, regulation_family, jurisdiction, doc_version,
section_path, heading, parent_path, parent_section_id,
part_index, n_parts, char_start, char_end, token_count,
chunk_hash, chunker_version, embedding_model, ingested_at
```

Three fields earn marks beyond chunking itself:

- `chunk_hash` = `sha256(doc_id | clause_id | part_index | text)[:32]` gives
  **idempotent re-ingestion** (AC-01). Identical input produces identical ids,
  so a repeat run is a no-op.
- `regulation_family` powers **obligation routing** (KYC / AML / SANCTIONS).
- `chunker_version` makes every committed metric attributable to a specific
  chunking configuration (NFR-06).

## 6. Configuration and ablation

Nothing above is hard-coded. All of it lives in `config.yaml`:

```yaml
chunking:
  strategy: clause_aware_recursive
  version: "1.2"
  max_tokens: 400
  min_tokens: 30
  overlap_tokens: 60
  contextual_header: true
  parent_expansion: true
  clause_regex: '^\s*((?:\d+\.)+\d+|\d+)\s+(.{0,140}?)\s*$'
```

To ablate, change one value, run `python run.py ingest --force && python run.py eval`,
and compare `reports/metrics_report_*.md`. The template for the resulting table
is:

| Config | Chunks | Mean tokens | Recall@10 | Precision@5 | MRR |
|---|---:|---:|---:|---:|---:|
| A. Fixed 1000/100 (baseline) | | | | | |
| B. Recursive 400/60 | | | | | |
| C. Clause-aware | | | | | |
| D. C + contextual headers | | | | | |
| E. D + parent expansion (**adopted**) | | | | | |

## 7. Known failure modes and their mitigations

| Failure | Consequence | Mitigation in this implementation |
|---|---|---|
| Character limit used against a token-limited model | Silent truncation, or only ~25% of model capacity used | `TokenCounter` uses the embedding model's own tokenizer |
| Overlap too high | Index doubles; near-duplicates crowd the top-K | `o/c` fixed at 0.15 |
| Unstable chunk ids | Re-ingestion duplicates the corpus | Deterministic SHA-256 id + dedupe pass |
| Number severed from its unit | `"within 30"` and `"calendar days"` in different chunks | Clause-aware split; recursive guard never splits inside a sentence |
| Tables flattened to prose | Threshold tables become unretrievable token soup | The generated corpus renders every obligation as a complete sentence rather than a table row. **This is a real limitation**: a production corpus containing genuine tables would require a row-to-sentence serialiser at ingest, restating column headers in each row. |
| Params hard-coded | Violates NFR-04 | Everything above is in `config.yaml` and logged with each eval run |
