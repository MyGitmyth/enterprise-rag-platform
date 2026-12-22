# Enterprise Document Intelligence

A local-first, citation-driven document question-answering system for enterprise policies. It demonstrates how to build a retrieval-augmented application that returns inspectable evidence rather than treating an LLM response as an authoritative answer.

**Status:** Working MVP. Offline mode is tested; the optional live Ollama path is not yet benchmarked.

## Why this project?

Employees often need precise answers from internal documents, but generic chatbots can invent details or obscure their sources. This application ingests a small policy corpus, retrieves relevant passages, and returns exact quotations with source, section, and location. When it cannot identify sufficient evidence, it abstains.

## Architecture

```mermaid
flowchart LR
    A[Markdown / Text / PDF] --> B[Section-aware ingestion]
    B --> C[Chunks with provenance]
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
    I --> J[CLI / API response]
```

## Engineering highlights

- Section-aware Markdown ingestion, plain text and optional native-text PDF extraction, with stable deterministic chunk IDs and provenance.
- Dependency-free BM25 lexical ranking; optional dense embeddings through local Ollama, fused using weighted reciprocal rank fusion.
- Evidence-first answers with exact quotations and citation metadata; documents are treated as untrusted input.
- Deterministic offline demo that needs no API key, paid model, GPU or cloud account.
- FastAPI interface with validated request payloads and an interactive OpenAPI documentation page.
- Unit and API integration tests, an executable retrieval benchmark, and a GitHub Actions workflow.
- Container definition running as an unprivileged user.

## Quick start

Python 3.10+ is required. All commands below run from the repository root.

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

## Run the API

```bash
python -m pip install -e ".[api,pdf]" httpx
uvicorn enterprise_rag.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs in your browser, or use:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Who approves purchase orders above 5000 dollars?","k":3}'
```

The API currently serves the offline lexical/extractive mode. Its corpus is loaded at startup; `CORPUS_DIR` changes the corpus directory. It is a local demonstration, not an authenticated multi-tenant service.

## Optional local LLM and semantic retrieval

With Ollama installed and running locally, pull the models and opt in explicitly:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b
enterprise-rag --ollama "What authentication do privileged accounts require?"
```

The optional path computes local dense embeddings and fuses their rankings with BM25. The LLM selects exact source passages; unknown chunk IDs and unmatched quotations are rejected. Model failures result in abstention during selection. Index embedding failures currently surface as errors. API mode does not enable the optional model.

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
| Expected quotation success | 100% | 12 answerable queries |
| Abstention on unanswerable examples | 100% | 3 unanswerable queries |
| Local unit and API tests | 17/17 | Included test suite |

The full per-question results are in [evaluation/results.json](evaluation/results.json). These queries were authored alongside six synthetic policy documents; results demonstrate reproducibility, **not general-purpose accuracy** or real-world enterprise performance. No live LLM benchmark is represented.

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
- The index is in memory and rebuilt at startup. There is no access control, persistence, incremental ingestion, distributed search, reranker or production monitoring yet.
- No confidential employer, assessment, or classroom materials are included.

See [design decisions](docs/design.md) for tradeoffs and the next development iteration.
