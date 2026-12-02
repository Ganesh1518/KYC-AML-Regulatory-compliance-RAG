# Chunking Ablation Template

Rubric 7.2 awards marks for chunking strategy **and rationale**. A written
justification scores; a justification supported by a committed ablation table
scores at the top of the band. This file is the harness for producing that
table.

## Method

Change one value in `config/config.yaml` -> `chunking:`, then run:

```bash
python run.py ingest --force
python run.py eval --no-ragas      # deterministic metrics only, no API key needed
```

Copy the resulting numbers from `reports/metrics_report_*.md` into the row
below. Using `--no-ragas` isolates the chunking effect from generator
variance and makes the whole ablation runnable offline.

## Configurations to compare

| # | `strategy` | `max_tokens` | `overlap_tokens` | `contextual_header` | `parent_expansion` |
|---|---|---:|---:|---|---|
| A | `clause_aware_recursive` | 1000 | 100 | false | false |
| B | `clause_aware_recursive` | 400 | 60 | false | false |
| C | `clause_aware_recursive` | 400 | 60 | false | false |
| D | `clause_aware_recursive` | 400 | 60 | **true** | false |
| E | `clause_aware_recursive` | 400 | 60 | **true** | **true** |

Configuration E is the committed default.

## Results

| Config | Chunks | Mean tokens | Recall@5 | Recall@10 | Precision@5 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A. Large chunks, no augmentation | | | | | | | |
| B. Reduced chunk budget | | | | | | | |
| C. Clause-aware baseline | | | | | | | |
| D. C + contextual headers | | | | | | | |
| E. D + parent expansion (**adopted**) | | | | | | | |

Baseline reference from the committed run: configuration E produces **203
chunks** from 32 documents / 210 clauses, with 11 sub-minimum clauses merged
forward into their same-section sibling (all 210 clause ids remain citable via
`ChunkMetadata.merged_clause_ids`).

## What to expect and why

- **A -> B** should improve Precision@5. Larger chunks dilute the relevance
  density `alpha`; see the signal-dilution table in `chunking-rationale.md`.
- **C -> D** should improve BM25-driven recall most. The header injects the
  document title, family and clause heading into the indexed text, giving the
  lexical leg terms it otherwise has no way to match.
- **D -> E** should leave retrieval metrics roughly unchanged while improving
  generation quality, because parent expansion changes what reaches the LLM,
  not what is indexed. Measure that effect with `python run.py eval` (with
  RAGAS) and compare `faithfulness`, not Recall@k.

If an observed result contradicts these expectations, record the actual number
and the explanation. A documented surprise is stronger evidence of real
measurement than a table that matches the prediction exactly.
