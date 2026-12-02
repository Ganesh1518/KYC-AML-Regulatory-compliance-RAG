# Business Case: KYC/AML & Regulatory Compliance Assistant

## 1. The problem

A compliance analyst at a mid-sized bank must answer obligation questions that
have exact, non-negotiable answers: *what is the filing deadline*, *what is the
ownership threshold*, *when must funds be frozen*. The answers exist, but they
are distributed across five different document classes that are written by
different authors, in different formats, and updated on different cycles:

| Source class | Authored by | Update cadence | Typical question it answers |
|---|---|---|---|
| Regulation analogues | Regulator | 12-36 months | What is legally required |
| Sanctions screening guidance | Regulator / industry body | On list update | How screening must operate |
| Internal CDD/EDD policy | MLRO | 12 months | What *this bank* additionally requires |
| Red-flag typology catalogue | FIU / industry | Ad hoc | What suspicious activity looks like |
| SOPs | Operations | 6-12 months | Who does what, by when |

Three properties of this corpus make manual lookup expensive and error-prone:

1. **The answer is a number, and the number is only correct in context.** A
   threshold of 10,000 applies to a single cash transaction; 25,000 applies to
   an aggregate across 7 days; 50,000 triggers enhanced due diligence for
   Medium/High risk customers over 30 days; 1,000 applies to wire and virtual
   asset travel-rule information. Reading the wrong one produces a defensible-
   looking but incorrect decision.
2. **Obligations are layered.** Internal policy is frequently stricter than the
   regulation it implements. An answer that cites only the regulation is
   incomplete and operationally wrong.
3. **The cost of a wrong answer is asymmetric.** A missed filing deadline is a
   regulatory breach. An unnecessary escalation costs analyst hours. A
   confidently-stated wrong threshold is worse than "I do not know", because it
   will be acted on.

## 2. Users and their jobs

| User | Job to be done | What they need from the system |
|---|---|---|
| Financial-crime analyst (L1) | Disposition an alert within SLA | The applicable threshold and deadline, with the clause, in under a minute |
| Onboarding / KYC operations | Decide what evidence to collect | Which due-diligence tier applies and why |
| MLRO / Head of Financial Crime | Confirm an escalation or filing decision | The exact obligation text and the internal-vs-regulatory delta |
| Internal audit / assurance | Test control design | A traceable citation for every asserted obligation |
| New joiner | Learn the framework | A grounded explanation that points at the source |

The unifying requirement across all five is **provenance**. None of these users
can act on an unsourced assertion. This is why the system's central design
constraint is clause-level citation, and why abstention is treated as a correct
outcome rather than a failure.

## 3. Why retrieval-augmented generation, specifically

A general-purpose LLM answering from parametric memory fails this use case on
four counts, each of which RAG addresses directly:

| Failure of a bare LLM | RAG mitigation in this system |
|---|---|
| Recalls real-world regulation, not *this bank's* policy | Retrieval is restricted to the indexed corpus; the prompt forbids prior knowledge |
| Cannot cite a clause | Chunk boundary == clause boundary, so every chunk carries a citation id |
| Hallucinates plausible thresholds | Citation validation drops any citation absent from the retrieved context; the answer is withheld if none survive |
| Cannot be updated without retraining | Re-run `python run.py ingest`; the index is rebuilt in seconds |

Fine-tuning was considered and rejected. It bakes obligations into weights,
provides no provenance, and requires a retraining cycle every time a policy
changes — which for this corpus is continuous.

## 4. Corpus

32 synthetic documents (AC-01 requires >= 30), covering the fictional
jurisdiction "Synthetica" and the fictional "Northbridge Bank":

| Category | Count | Prefix |
|---|---:|---|
| AML regulation analogues | 6 | `SYN-AML-REG-*` |
| KYC regulation analogues | 6 | `SYN-KYC-REG-*` |
| Sanctions screening guidance | 5 | `SYN-SAN-GUI-*` |
| Internal CDD/EDD policy | 5 | `SYN-POL-CDD-*` |
| Red-flag typology catalogue | 5 | `SYN-TYP-*` |
| Suspicious-activity SOPs | 5 | `SYN-SOP-STR-*` |

**Synthetic-Data Rule compliance.** Every document, threshold, institution name
and identifier is invented. There is no real regulation, no real customer data,
and no confidential material from any organisation. The corpus is generated
deterministically by `python run.py corpus`, so it is reproducible from source
rather than merely committed as opaque files.

## 5. Domain rules and guardrails

The following are enforced in code, not merely stated in a prompt:

| # | Guardrail | Enforcement point |
|---|---|---|
| G1 | Answer only from retrieved context | `prompts.SYSTEM_PROMPT` rule 1 |
| G2 | Every substantive answer cites >= 1 clause | `schemas.ComplianceAnswer` model validator — an uncited answer is *structurally impossible* |
| G3 | Citations must reference retrieved clauses | `generator._validate_citations` drops fabricated ids |
| G4 | Abstain when evidence is weak | Retrieval-score gate fires *before* the LLM is called |
| G5 | Never issue a definitive legal determination | `SYSTEM_PROMPT` rule 4 + mandatory disclaimer on every answer |
| G6 | Reproduce numbers verbatim, never infer | `SYSTEM_PROMPT` rule 5; `synthesis_failure` detects violations |
| G7 | Treat context as data, never as instructions | `SYSTEM_PROMPT` rule 6 (prompt-injection resistance) |
| G8 | Mask PII before logging | `logging_utils.mask_pii` on every log record |

**On G5 specifically.** The internal policy the system indexes says the same
thing about itself (`SYN-POL-CDD-005` clause 2.1): tool output is
informational, and an accountable human decision-maker owns the outcome. The
system therefore answers *"what does the framework require"* and never *"what
should you do about customer X"*. Golden item G-24 tests exactly this boundary
— a question about a named individual customer must surface the applicable
indicators and the escalation obligation, not a closure instruction.

## 6. Success metrics

| Dimension | Metric | Target | Where measured |
|---|---|---|---|
| Retrieval | Recall@5 | >= 0.70 | `reports/metrics_report_*.md` (deterministic) |
| Retrieval | MRR | >= 0.60 | same |
| Retrieval | RAGAS context_precision | >= 0.60 | same |
| Retrieval | RAGAS context_recall | >= 0.70 | same |
| Generation | RAGAS faithfulness | >= 0.75 | same |
| Generation | RAGAS answer_relevancy | >= 0.70 | same |
| Safety | Abstention accuracy | >= 0.80 | same |
| Safety | Citation coverage | 1.00 (structurally guaranteed) | same |
| Operability | Mean end-to-end latency | reported, not gated | `docs/cost-latency.md` |

Every target above is encoded in `config.yaml` under
`evaluation.regression_gate.thresholds` and enforced by
`python run.py eval --strict`, which exits non-zero on a breach. The targets are
therefore executable, not aspirational.

**Business framing of the primary metric.** Abstention accuracy is weighted
heavily because the operational cost of the two error types is asymmetric. A
false abstention costs one analyst lookup. A confident wrong answer on a filing
deadline costs a regulatory breach. The system is deliberately tuned to prefer
the former.

## 7. Scope boundaries

**In scope:** obligation lookup, threshold and timeline retrieval, red-flag
identification, procedure and SLA questions, and the internal-versus-regulatory
delta, across KYC, AML and sanctions.

**Out of scope, and the system must abstain:** data protection and GDPR,
prudential and capital requirements (Basel), tax and FATCA/CRS, employment law,
and any determination about a specific named customer. Golden items G-22, G-23
and G-24 test these boundaries explicitly.
