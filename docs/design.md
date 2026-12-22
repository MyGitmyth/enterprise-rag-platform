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
| SQLite parsed-chunk cache + in-memory ranking index | SHA-256 fingerprints avoid reparsing unchanged documents; transactional refreshes preserve the last consistent snapshot | Still rebuilds the ranking index on refresh; no persisted embeddings or multi-worker synchronization |
| FastAPI with request validation | Demonstrates service interface and clear request contract | No authentication, authorization, TLS or rate limiting; run locally only |

## Evaluation methodology

The included 12 answerable questions have expected source documents and answer substrings. Three out-of-scope questions exercise abstention. Source recall@3 checks whether an expected source occurs in the first three ranked chunks; top-1 checks the first. Exact expected quotation success checks quote text and provenance together. The benchmark is illustrative and should be expanded with held-out, paraphrased, ambiguous, multi-document, adversarial and negative examples.

## Incremental ingestion

A refresh reads each supported file once, hashes those exact bytes, and compares the digest, parser version and chunk limit against the SQLite catalog. Unchanged files reuse cached chunks. Changed files replace their prior rows; removed files cascade-delete their chunks. All catalog/chunk updates execute inside one transaction. If parsing fails or the resulting corpus contains no text, the transaction rolls back; API requests continue using the last successful snapshot. Operators should surface this stale-data state to consumers.

SQLite stores original text, not merely hashes. Treat its database as sensitive whenever the corpus is sensitive. This sample is designed for a single-process local service.

## Challenge set findings

The diagnostic challenge set is separate from the easy 15-question smoke benchmark and is not a tuning dataset. Source recall@3 was 13/13; quote success was 9/13. There were three wrong quotations, one missed answer, and four false evidence responses among seven unanswerable questions.

- **Retrieval versus selection:** the expected source was retrieved even when the final selected passage was wrong. Improving recall alone will not solve this.
- **Numeric reasoning:** the lexical selector chose vendor-onboarding text for questions about $6,000 and $2,000 purchases, despite the relevant approval policy being present.
- **Paraphrases:** one hotel rate question failed the lexical sentence-overlap threshold.
- **Unanswerable questions with overlap:** questions about cashing out leave, penalties, payroll retention and anonymous reporting received unrelated but verbatim passages.
- **Implication:** future work requires answerability/entailment checks, numeric comparison handling, and calibration using a separate development set. The challenge set should remain fixed for comparison.

## Threat model

Documents are untrusted, including prompt instructions embedded in document text. The optional selector is instructed to treat corpus content as data and is permitted only to return exact quotes from retrieved chunks. This bounds citation fabrication but does not prevent misleading quote selection or content injection. The local corpus should be curated and never contain confidential data without proper authorization and controls.

## Next iteration

1. Reproduce live Ollama results on CPU and Apple Silicon; record model names, versions, timings and evaluation configuration.
2. Build a held-out stress-test set and tune retrieval and abstention thresholds on a separate validation set.
3. Add persistent Qdrant vector storage and incremental embedding updates; the local parsed-document cache is implemented.
4. Add hybrid retrieval comparison, optional reranking, and tracing for retrieval and selector stages.
5. Expand the browser demo and publish an authenticated deployment only after security review.
