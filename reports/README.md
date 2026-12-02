# Reports

Generated evidence artefacts (Evidence-in-Repo Rule). These files are produced
by the evaluation harness and are committed so every quality claim in the
documentation can be checked against a committed artefact.

Regenerate everything with:

    python run.py eval        # requires GOOGLE_API_KEY
    python run.py compare     # requires GOOGLE_API_KEY

Produced files:

| File | Contents | Criterion |
|---|---|---|
| `eval_report_<model>.json` | Full machine-readable report: fingerprint, all metrics, every per-question record | AC-08, AC-09 |
| `metrics_report_<model>.md` | Deterministic retrieval metrics, RAGAS metrics, regression-gate result, per-question table | AC-08, AC-09 |
| `failure_taxonomy_<model>.md` | Failure distribution and the subsystem responsible for each category | rubric 7.5 |
| `sample_answers_<model>.md` | Committed sample outputs showing clause-level provenance and the abstention path | AC-02, AC-05 |
| `eval_records_<model>.csv` | Per-question rows for spreadsheet analysis | AC-08 |
| `model_comparison.json` / `.md` | Two-model comparison, weighted selection score, written rationale | AC-10 |

Deterministic metrics reproduce exactly for a given index. RAGAS metrics use an
LLM judge and will vary slightly between runs; that is why both layers are
reported side by side.
