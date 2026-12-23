# Enterprise Document Intelligence

**[Try the hosted interactive demo](https://mygitmyth.github.io/MyGitmyth/demos/rag/)** — no installation or API key. Hosted mode runs deterministic Python in the browser; optional server-side integrations require the local setup described below.

![Tests](https://github.com/MyGitmyth/enterprise-rag-platform/actions/workflows/ci.yml/badge.svg)

A local-first, citation-driven document question-answering system for enterprise policies. It demonstrates how to build a retrieval-augmented application that returns inspectable evidence rather than treating an LLM response as an authoritative answer.

**Status:** v0.4 — working local MVP with a browser demo, persistent parsed-document cache, and explicitly opt-in local LLM evidence selection. Offline mode is tested; live model results are separate.

## Why this project?

Employees often need precise answers from internal documents, but generic chatbots can invent details or obscure their sources. This application ingests a small policy corpus, retrieves relevant passages, and returns exact quotations with source, section, and location. When it cannot identify sufficient evidence, it abstains.

## Demo screenshot

Captured from the actual running application by the GitHub Actions browser smoke test using synthetic data.

![Completed interactive demo](docs/demo.png)

## Architecture

```mermaid
flowchart LR
    A[Markdown / Text / PDF] --> B[Section-aware ingestion]
    B --> C[SQLite cache: chunks and SHA-256 fingerprints]
    C --> D[BM25 index]
    C -. Optional .-> E[Ollama embeddings]
    Q[Question] --> D
    Q -. Optional .-> E
    D --> F[Ranked evidence / RRF]
    E -. Optional .-> F
    F --> G[Extractive evidence selection]
    F -. Optional .-> H[Ollama citation selection]
    G --> I[Exact quote validation and response]
    H --> I
    I --> J[CLI / FastAPI browser demo]
```

## Engineering highlights

- Section-aware Markdown ingestion, plain text and optional native-text PDF extraction, with stable deterministic chunk IDs and provenance.
- Dependency-free BM25 lexical ranking; optional dense embeddings through local Ollama, fused using weighted reciprocal rank fusion.
- Evidence-first answers with exact quotations and citation metadata; documents are treated as untrusted input.
- Deterministic offline demo that needs no API key, paid model, GPU or cloud account.
- FastAPI interface with validated request payloads, interactive OpenAPI docs, and a responsive browser demo with citations, ranked retrieval diagnostics and corpus refresh.
- SQLite-backed parsed-document cache with SHA-256 change detection; atomic updates, deletions and rollback on parse failures. Ranking indexes are rebuilt from cached chunks after refresh.
- Unit and API integration tests, an executable retrieval benchmark, and a GitHub Actions workflow.
- Container definition running as an unprivileged user.

## Install a versioned release

Download the wheel from [GitHub Releases](https://github.com/MyGitmyth/enterprise-rag-platform/releases) after the release checks pass, then run:

```bash
python -m pip install ./enterprise_rag_platform-0.4.0-py3-none-any.whl
enterprise-rag "How many days of annual paid leave do full-time employees accrue?"
```

The fictional six-document corpus ships inside the wheel, so the command works from any directory without a model, API key, or cloned repository. Use `--corpus /path/to/documents` with your own local Markdown/text/PDF folder (install the PDF extra for native-text PDFs). This package is not published on PyPI.

## Quick start

Python 3.10+ is required. The editable-install commands below run from the repository root; the installed CLI uses its bundled fictional corpus by default.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
enterprise-rag "How many days of annual paid leave do full-time employees accrue?"
```

Expected response (abridged):

```json
{
  "status": "evidence_found",
  "answer": "[1] Full-time employees accrue 18 days of annual paid leave per calendar year.",
  "citations": [{
    "source": "leave.md",
    "section": "Annual leave",
    "location": "lines 4-6",
    "quote": "Full-time employees accrue 18 days of annual paid leave per calendar year."
  }],
  "mode": "extractive"
}
```

Try an out-of-scope question:

```bash
enterprise-rag "What is the cafeteria lunch menu?"
```

The system returns `insufficient_evidence` for that example.

## Use retrieval as a building block

Instead of selecting a model-generated quote, call the retrieval-only endpoint to obtain ranked evidence with exact chunk text and provenance. It works with the configured BM25 or Qdrant retriever. The semantic Qdrant mode may call a local embedding model, but the endpoint never invokes an LLM evidence selector.

```bash
curl -X POST http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many days of annual paid leave accrue?","k":3}'
```

Each hit includes its stable chunk `id`, source, section, location, exact text, rank and lexical/dense/fusion scores. A content-derived `corpus_revision` identifies the exact ordered chunk snapshot and is shared by `/health`, `/documents`, `/retrieve` and `/ask`. An unchanged refresh keeps the revision; a content edit changes it. Scores are retriever-specific ranking signals, not calibrated probabilities. Do not expose this API publicly: it returns raw local document text without authentication.

## Run the API

```bash
python -m pip install -e ".[api,pdf]" httpx
uvicorn enterprise_rag.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/** for the interactive query demo, or http://127.0.0.1:8000/docs for OpenAPI documentation. The browser demo shows source passages, retrieval rankings, indexed documents and change statistics.

Or use the API directly:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Who approves purchase orders above 5000 dollars?","k":3}'
```

The API defaults to offline lexical/extractive mode. With a local Ollama service running, set `ENABLE_OLLAMA=1 OLLAMA_CHAT_MODEL=qwen3:4b` when starting Uvicorn, then select Local Ollama in the browser or pass `"mode":"ollama"` to `POST /ask`. This uses BM25 retrieval and model-assisted citation selection; request failures are visible server errors. Hybrid dense retrieval remains available through the CLI. `CORPUS_DIR` changes the corpus directory and `CORPUS_DB` changes the SQLite cache path (default: `.cache/corpus.sqlite3`). The cache contains document text and must remain private for any sensitive corpus.

| Endpoint | Purpose |
|---|---|
| `GET /` | Browser demo |
| `GET /health` | Index metrics and latest refresh counts |
| `GET /documents` | Source catalog |
| `POST /refresh` | Reconcile added, changed and removed documents |
| `POST /retrieve` | Ranked evidence chunks and corpus revision; no answer selector |
| `POST /ask` | Query a complete index snapshot |

This is a local demonstration, not an authenticated multi-tenant service. A failed refresh preserves the previous usable snapshot and returns an error; callers must not mistake that snapshot for current data.

## Optional local LLM and semantic retrieval

With Ollama installed and running locally, pull the models and opt in explicitly:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b
enterprise-rag --ollama "What authentication do privileged accounts require?"
```

The optional path computes local dense embeddings and fuses their rankings with BM25. The LLM selects exact source passages; unknown chunk IDs and unmatched quotations are rejected. Model failures result in abstention during selection. Index embedding failures currently surface as errors. API mode supports explicitly opt-in chat evidence selection using lexical retrieval; the dense hybrid path remains CLI-only.

**Validation status:** dense fusion and citation handling were unit tested with deterministic test doubles; the live Ollama models and Docker image were not run in the initial development environment.

## Evaluation

```bash
python -m unittest discover -s tests -v
python evaluation/run.py --output evaluation/results.json
```

Results from the included synthetic, 15-question demo corpus:

| Metric | Result | Denominator |
|---|---:|---:|
| Source retrieval recall@3 | 100% | 12 answerable queries |
| Source retrieval top-1 | 100% | 12 answerable queries |
| Source retrieval MRR | 1.000 | 12 answerable queries |
| Expected quotation success | 100% | 12 answerable queries |
| Abstention on unanswerable examples | 100% | 3 unanswerable queries |
| Local unit and API tests | 30/30 | Included test suite |

Mean reciprocal rank (MRR) averages the reciprocal rank of the first retrieved expected source over the answerable queries: rank 1 scores 1, rank 3 scores 1/3, and a miss scores 0, so it makes ranking position explicit where recall@3 only records presence. Each case in the results also carries its own `reciprocal_rank` (`null` for unanswerable questions, which are excluded from the mean). Like the other figures here, it describes this small synthetic benchmark only.

The full per-question results are in [evaluation/results.json](evaluation/results.json). These queries were authored alongside six synthetic policy documents; results demonstrate reproducibility, **not general-purpose accuracy** or real-world enterprise performance. No live LLM benchmark is represented.

### Challenge evaluation

A separate 20-question diagnostic set tests paraphrases, numerical comparisons, and out-of-scope requests that share policy vocabulary. No retrieval or answer-selection tuning was performed against these cases.

| Metric | Result |
|---|---:|
| Expected source recall@3 | 13/13 (100%) |
| Expected quotation success | 9/13 (69.2%) |
| Correct abstention on unanswerable questions | 3/7 (42.9%) |
| False evidence on unanswerable questions | 4/7 |

Reproduce with:

```bash
python evaluation/stress.py --output evaluation/stress_results.json
```

Exact quotations are not a substitute for semantic answer validation. Inspect [the detailed challenge results](evaluation/stress_results.json) and [failure analysis](docs/design.md#challenge-set-findings).

### Browser checks

An additional CI job installs Chromium through Playwright, checks the UI for evidence, abstention, refresh and mobile overflow, and uploads a screenshot as a workflow artifact. To run it locally:

```bash
python -m pip install -e ".[api]" playwright
python -m playwright install chromium
python tests/browser_smoke.py
```

The browser job captures a real completed evidence query as a downloadable screenshot. [See browser workflow runs and screenshot artifacts](https://github.com/MyGitmyth/enterprise-rag-platform/actions/workflows/ci.yml). The [cross-repository HTTP evaluation](https://github.com/MyGitmyth/llm-eval-observability/tree/main/integration) exercises this API against the authored gold cases. The [live local model smoke](https://github.com/MyGitmyth/llm-eval-observability/actions/workflows/live-model.yml) records actual local model requests when available.

## Repository structure

```
src/enterprise_rag/    Ingestion, search, response engine, Ollama, CLI, API
data/policies/         Synthetic Northstar example documents
evaluation/            Versioned evaluation queries, runner, and measured results
tests/                 Unit and API tests
docs/                  Design decisions, risks, and next steps
.github/workflows/     CI configuration
```

## Limitations and next steps

- Exact source quotations establish provenance but do not guarantee relevance, truth, completeness or resistance to prompt injection.
- Lexical abstention is a simple uncalibrated overlap heuristic. It can answer an unrelated question sharing key terms or miss a paraphrase.
- The included PDFs adapter extracts native text only; scanned/OCR, table structure, layout, and complex documents need further work.
- Parsed text is cached in SQLite, but the BM25 ranking index is rebuilt on refresh. Embeddings are not persisted. There is no authentication, distributed search, reranker or production monitoring yet.
- No confidential employer, assessment, or classroom materials are included.

See [design decisions](docs/design.md) for tradeoffs and the next development iteration.

## Optional Qdrant hybrid retrieval

```bash
pip install -e '.[api,vector]'
RAG_RETRIEVER=qdrant-hash uvicorn enterprise_rag.api:app
```

This uses the actual Qdrant Python client's in-memory collection and cosine query API, not a simulated vector database. BM25 rankings and positive vector hits are combined with weighted reciprocal rank fusion. Retrieval diagnostics include both lexical and dense scores. The default feature-hash encoder is deterministic and does **not** claim semantic embedding quality.

For actual model embeddings, start local Ollama, pull `nomic-embed-text`, and launch with `RAG_RETRIEVER=qdrant-ollama`. The same Qdrant collection and citation guard are used. This variant requires local model availability; the CI Qdrant job uses the deterministic encoder, no external vector service. Local Qdrant collections are rebuilt on each corpus refresh; SQLite retains the parsed corpus cache. No hosted vector cluster is provisioned.

**Verified integration:** The Qdrant CI job completed successfully using the real client and a deterministic hash encoder. [GitHub Actions evidence](https://github.com/MyGitmyth/enterprise-rag-platform/actions/runs/51088907363).

## Structure-aware parsing, reranker and shared model gateway

Markdown parser v2 preserves short fenced code blocks and pipe-table groups as atomic chunks, with exact line spans and original whitespace. Oversized blocks are split to keep the configured word bound; parser versioning automatically invalidates old cache entries. PDF ingestion remains native extracted text (no claim of OCR or layout reconstruction).

Set `RAG_RERANK=1` to re-rank a bounded candidate pool using first-stage rank, token coverage and ordered bigrams. The optional second stage works with BM25 and the existing Qdrant dense/hybrid backends. It is a transparent heuristic, not a trained cross-encoder.

Reproduce a comparison on the unchanged challenge set:

```bash
python evaluation/compare_retrievers.py
# With .[vector], Ollama and nomic-embed-text running locally:
python evaluation/compare_retrievers.py --semantic --output semantic-comparison.json
```

| 20-case challenge metric | BM25 | BM25 + rerank |
|---|---:|---:|
| Source recall@3 (13 answerable) | 13/13 | 13/13 |
| Expected quote success | 9/13 | 9/13 |
| Negative abstention | 3/7 | 3/7 |

The reranker did **not** improve these measured lexical outcomes and adds some latency. It is opt-in; see [per-case results](evaluation/retriever_comparison.json). The simple 15-case sanity benchmark still passes; the challenge failures remain documented.

Optional shared gateway mode: run [Smart LLM Gateway](https://github.com/MyGitmyth/smart-llm-gateway) on port 8088 with a synthetic-data team token and Ollama route. Start RAG with `ENABLE_GATEWAY=1 GATEWAY_TEAM_TOKEN=...`, then POST `{"question":"How many annual paid leave days accrue?","mode":"gateway","k":3}` to `/ask`. The gateway requests provider JSON-object mode when available; an exact-substring citation guard still validates model-selected quotes. Model failures or malformed JSON cannot produce unchecked free-form answers. The `live-model-integration` CI job evaluates actual Ollama embeddings in Qdrant and exercises the shared gateway from both RAG and the HR collaboration service; see Actions for measured results. Quote matching is not entailment validation, and the demo is not suitable for confidential records.

The [first live cross-project run](https://github.com/MyGitmyth/enterprise-rag-platform/actions/runs/51248617744) accounted for three real model calls (525 tokens), found the expected leave source with semantic Qdrant search, and completed both HR advisory calls. The RAG model emitted an invalid selector response and safely abstained; the gateway transport passed, but this was **not** a successful RAG answer. The follow-up gateway JSON-object mode is intended to make the selector more reliable and remains subject to exact-quote validation.

The [follow-up live run](https://github.com/MyGitmyth/enterprise-rag-platform/actions/runs/51249194111) passed after adding JSON-object mode: real Qdrant semantic retrieval returned the expected leave passage, and the Ollama selector returned an exact validated 18-day policy citation. The two HR advisory calls also succeeded (three actual gateway attempts, 524 accounted tokens, zero unknown attempts). See [the observed integration result](evaluation/live_integration_results.json). This is one successful live question, not a broad model accuracy estimate; the 20-case retrieval challenge metrics did not improve.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for focused contributions and [SECURITY.md](SECURITY.md) for responsible vulnerability reporting. Please suggest reproducible retrieval/evaluation improvements using synthetic or public data. If this project is useful to you, a star is appreciated.
