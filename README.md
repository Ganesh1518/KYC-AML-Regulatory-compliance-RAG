# KYC/AML & Regulatory Compliance Assistant (RAG)

A retrieval-augmented compliance assistant over a synthetic KYC / AML /
sanctions corpus. It answers obligation questions with **clause-level
citations**, **abstains** when the corpus does not support an answer, and emits
a **validated structured object** containing the applicable rule, threshold,
timeline and required action.

Runs entirely locally except for Gemini generation calls. **No Docker. No
external database service. pip and Python only.**

---

## 1. Environment — read this first

The two versions that cause almost all setup failures are pinned:

| Component | Required | Why it matters |
|---|---|---|
| Python | **3.12.x** | 3.13+ often has no matching `torch 2.8.0` or `faiss-cpu` wheel. 3.11 works but 3.12 is what this was built against. |
| torch | **2.8.0** | Pinned in `requirements.txt`. |

`run.py` checks the Python version on startup and refuses to run on anything
below 3.11, with a message telling you what to install.

### 1.1 macOS (personal machine — do this first)

```bash
# 1. Install Python 3.12 if you do not have it
brew install python@3.12
python3.12 --version          # expect: Python 3.12.x

# 2. From the project folder, create and activate a virtual environment
cd kyc-aml-rag
python3.12 -m venv .venv
source .venv/bin/activate

# 3. Confirm you are inside the venv on the right interpreter
python --version              # expect: Python 3.12.x
which python                  # expect: .../kyc-aml-rag/.venv/bin/python

# 4. Upgrade pip before installing anything
python -m pip install --upgrade pip setuptools wheel

# 5. Install dependencies
pip install -r requirements.txt

# 6. Verify the two critical packages
python -c "import torch, faiss; print('torch', torch.__version__); print('faiss ok')"
# expect: torch 2.8.0
```

**Apple Silicon note.** On an M-series Mac, `torch` will detect the `mps`
backend and `resolve_device()` will select it automatically. If you hit any MPS
instability, force CPU with no code change:

```bash
export KYC_RAG_DEVICE=cpu
```

**If `pip install torch==2.8.0` fails on macOS**, you are almost certainly on
Python 3.13+. Check with `python --version` and rebuild the venv with 3.12.

### 1.2 Windows (company laptop)

```bat
:: 1. Verify Python 3.12 is installed. If `py -0` does not list 3.12,
::    install it from python.org (tick "Add python.exe to PATH").
py -0
py -3.12 --version

:: 2. From the project folder, create and activate the venv
cd kyc-aml-rag
py -3.12 -m venv .venv
.venv\Scripts\activate

:: 3. Confirm the interpreter
python --version
where python

:: 4. Upgrade pip
python -m pip install --upgrade pip setuptools wheel

:: 5. Install dependencies (CPU torch build - correct for a laptop with no GPU)
pip install -r requirements.txt

:: 6. Verify
python -c "import torch, faiss; print('torch', torch.__version__); print('faiss ok')"
```

**PowerShell activation instead of cmd:**

```powershell
.venv\Scripts\Activate.ps1
# If blocked by execution policy, run once in the same session:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**Corporate-network issues.** If pip cannot reach PyPI through a proxy:

```bat
pip install -r requirements.txt --proxy http://user:pass@proxy.company.com:8080
:: or, if an internal mirror exists:
pip install -r requirements.txt --index-url https://your-internal-mirror/simple --trusted-host your-internal-mirror
```

**If `torch==2.8.0` will not install on Windows**, install the CPU wheel
explicitly first, then the rest:

```bat
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Model downloads.** The first run downloads two models from HuggingFace
(~130 MB total): `BAAI/bge-small-en-v1.5` and
`cross-encoder/ms-marco-MiniLM-L-6-v2`. If HuggingFace is blocked on the
corporate network, download them on your Mac and copy the cache folder across.
Set `HF_HOME=.hf_cache` in `.env` on both machines to keep the cache inside the
project folder so it travels with it.

### 1.3 API key

```bash
# macOS / Linux
cp .env.example .env

# Windows
copy .env.example .env
```

Then edit `.env` and set `GOOGLE_API_KEY`. Get a key from
<https://aistudio.google.com/app/apikey>.

`.env` is git-ignored (NFR-01). **Never commit it.**

Retrieval, ingestion, and all deterministic retrieval metrics work **without**
a key. Only generation, RAGAS and the model comparison require one.

---

## 2. Run it

### The single command (NFR-02)

```bash
python run.py all
```

That performs: corpus generation -> chunk/embed/index -> golden-set evaluation
-> two-model comparison, and writes every artefact into `reports/`.

Without an API key it runs corpus generation, ingestion and a retrieval smoke
test, then stops cleanly.

### Individual commands

```bash
python run.py corpus                    # generate 32 synthetic documents
python run.py ingest                    # chunk -> embed -> FAISS + BM25
python run.py ingest --force            # rebuild even if unchanged

python run.py retrieve "beneficial ownership threshold"     # no API key needed
python run.py ask "What is the STR filing deadline?"
python run.py ask "..." --json                              # validated JSON output

python run.py eval                      # golden set -> reports/
python run.py eval --no-ragas           # deterministic metrics only, no LLM judge
python run.py eval --strict             # exit non-zero if the regression gate fails
python run.py compare                   # AC-10 two-model comparison

python run.py ui                        # Streamlit UI with citation highlighting
```

### Convenience launchers

```bash
# macOS
./scripts/run.sh setup      # create venv + install
./scripts/run.sh all        # full pipeline
```
```bat
:: Windows
scripts\run.bat setup
scripts\run.bat all
```

### Tests

```bash
pytest -v                   # full suite
pytest tests/test_ac03_hybrid_fusion.py -v   # a single acceptance criterion
```

Tests requiring a live Gemini key skip automatically when it is absent, so the
retrieval half of the suite runs offline anywhere.

---

## 3. What it does

```
question
  |
  +-- query transformation (rewrite / expand / decompose) + obligation routing
  |
  +-- dense retrieval  (bge-small -> FAISS IndexFlatIP)    -> ranked list A
  +-- sparse retrieval (BM25 over the same chunks)          -> ranked list B
  |
  +-- Reciprocal Rank Fusion (k = 60)                       -> 20 candidates
  +-- soft KYC/AML/SANCTIONS family boost
  |
  +-- cross-encoder reranking                               -> top 5
  +-- corrective retry if the best score < 0.35             -> widened pass
  |
  +-- abstention gate (best score < 0.30 -> refuse, no LLM call)
  +-- Gemini generation with grounding prompt
  +-- citation validation against retrieved chunks
  |
  v
validated ComplianceAnswer { answer, citations[], obligation{...}, confidence }
```

## 4. Layout

```
kyc-aml-rag/
├─ run.py                       single entry point (NFR-02)
├─ config/config.yaml           every parameter externalised (NFR-04)
├─ .env.example                 secrets template (NFR-01)
├─ src/kyc_rag/
│  ├─ config.py schemas.py logging_utils.py assistant.py
│  ├─ corpus/                   synthetic corpus generator (32 docs)
│  ├─ ingest/                   loader, clause-aware chunker, embedder, indexer
│  ├─ retrieval/                vector store, BM25, RRF fusion, reranker,
│  │                            query transformation, hybrid pipeline
│  ├─ generation/               Gemini client, grounding prompts, generator
│  ├─ evaluation/               metrics, RAGAS, failure taxonomy, harness,
│  │                            model comparison, regression gate
│  └─ app/                      CLI + Streamlit UI
├─ data/corpus/                 generated documents (committed)
├─ data/golden/golden_set.json  25 evaluation questions (committed)
├─ reports/                     evaluation artefacts (committed)
├─ docs/                        business case, chunking, embeddings,
│                               cost/latency, failure taxonomy
├─ specs/acceptance-criteria.md AC-01..AC-10 + traceability matrix
└─ tests/                       one test file per acceptance criterion
```

## 5. Key design decisions

| Decision | Rationale | Detail |
|---|---|---|
| Clause-aware chunking | Chunk boundary must equal citation boundary for AC-02 | `docs/chunking-rationale.md` |
| Small-to-big retrieval | Embed the clause (high relevance density), generate on the parent section | same |
| `bge-small-en-v1.5` | 512-token limit fits the 400-token budget; CPU-viable on a corporate laptop | `docs/embedding-selection.md` |
| FAISS `IndexFlatIP` | Exact cosine on unit vectors; approximate indexes only pay off above ~10^5 vectors | `retrieval/vector_store.py` |
| RRF over score addition | BM25 scores are unbounded, cosine is in [-1,1]; they are not commensurable | `retrieval/fusion.py` |
| Two-stage retrieve-then-rerank | Cross-encoder cost is 20 passes/query instead of 400, and does not grow with corpus size | `docs/cost-latency.md` |
| Abstain before generating | Safety and cost: an out-of-scope query costs zero generation tokens | `generation/generator.py` |
| Citation validator in the schema | An uncited answer is structurally impossible, not merely discouraged | `schemas.ComplianceAnswer` |

## 6. Git history (PR-driven)

The brief expects merge commits rather than direct pushes to `main`. Do the
work on branches and merge with `--no-ff` so the merge commits are visible:

```bash
git checkout -b feat/ingestion
# ... commit work ...
git checkout main && git merge --no-ff feat/ingestion -m "Merge: ingestion pipeline"

git checkout -b feat/retrieval
git checkout main && git merge --no-ff feat/retrieval -m "Merge: hybrid retrieval + RRF + reranking"

git checkout -b feat/evaluation
git checkout main && git merge --no-ff feat/evaluation -m "Merge: golden set, RAGAS, failure taxonomy"

git log --graph --oneline    # confirm the merge structure is visible
```

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ERROR: Python 3.13 detected` | Wrong interpreter | Rebuild the venv with `python3.12` / `py -3.12` |
| `No module named 'kyc_rag'` | Running a module directly | Always use `python run.py <command>` from the project root |
| `No vector index found` | Not ingested yet | `python run.py ingest` |
| `GOOGLE_API_KEY is not set` | No `.env` | `cp .env.example .env`, add the key. Or use `python run.py retrieve` |
| `faiss` import error on Windows | Wrong wheel | `pip install --force-reinstall faiss-cpu` inside the venv |
| Model download hangs | Corporate proxy / blocked HuggingFace | Set `HF_HOME=.hf_cache`, copy the cache from your Mac |
| Very slow first run | Downloading models | One-off; subsequent runs read the local cache |
| `Corpus unchanged ... Skipping re-embedding` | Idempotency guard working correctly | Use `--force` to rebuild anyway |

## 8. Scope and disclaimer

All documents, thresholds, institutions and identifiers are **synthetic** and
invented for this exercise. "Synthetica" and "Northbridge Bank" do not exist.
Nothing here is real regulation or real customer data.

Output is informational and is not legal or compliance advice. The system is
designed to abstain rather than guess, and to refer decisions about specific
customers to an accountable human decision-maker.
# KYC-AML-Regulatory-compliance-RAG
