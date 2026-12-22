# Design notes

## Problem and scope

This MVP addresses evidence discovery over a small, single-tenant, local enterprise document corpus. The example organization and policy documents are fictional.

## Decisions

| Decision | Rationale | Tradeoff |
|---|---|---|
| Deterministic Markdown chunking | Preserve source sections and stable citations | Complex structures, Markdown tables, and fence boundaries are not fully preserved |
| BM25 baseline | Fast, explainable and no credentials required | Weak on paraphrases and vocabulary mismatch |
| Opt-in Ollama dense embeddings | Local semantic search without transmitting corporate documents to a hosted LLM | Live model latency and recall need measurement; no vector database persistence |
| Weighted RRF | Rank fusion does not assume calibrated score scales | Weights and rank cutoff are heuristics that need held-out evaluation |
| Verbatim evidence selection | Reduces unsupported free-form generation and makes verification inspectable | Exact quotes can still be irrelevant, incorrect, incomplete or adversarial |
| In-memory index | Easily reproducible for the demonstration corpus | Not suitable for large-scale persistent or multi-user workloads |
| FastAPI with request validation | Demonstrates service interface and clear request contract | No authentication, authorization, TLS or rate limiting; run locally only |

## Evaluation methodology

The included 12 answerable questions have expected source documents and answer substrings. Three out-of-scope questions exercise abstention. Source recall@3 checks whether an expected source occurs in the first three ranked chunks; top-1 checks the first. Exact expected quotation success checks quote text and provenance together. The benchmark is illustrative and should be expanded with held-out, paraphrased, ambiguous, multi-document, adversarial and negative examples.

## Threat model

Documents are untrusted, including prompt instructions embedded in document text. The optional selector is instructed to treat corpus content as data and is permitted only to return exact quotes from retrieved chunks. This bounds citation fabrication but does not prevent misleading quote selection or content injection. The local corpus should be curated and never contain confidential data without proper authorization and controls.

## Next iteration

1. Reproduce live Ollama results on CPU and Apple Silicon; record model names, versions, timings and evaluation configuration.
2. Build a held-out stress-test set and tune retrieval and abstention thresholds on a separate validation set.
3. Add persistent Qdrant storage, content-change detection, and incremental re-indexing.
4. Add hybrid retrieval comparison, optional reranking, and tracing for retrieval and selector stages.
5. Add a demo frontend, screenshots, and authenticated deployment only after security review.
