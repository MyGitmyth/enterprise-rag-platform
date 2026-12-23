# Changelog

## Unreleased

- Retrieval evaluation now reports mean reciprocal rank (`source_mrr`, plus per-case `reciprocal_rank`) alongside recall@3 and top-1, averaged over answerable questions only.

## v0.4.0

- Installable distribution with bundled fictional sample corpus; CLI works outside repository.
- Retrieval-only API returning ranked evidence text, stable chunk provenance and ranking scores.
- Content-derived corpus revisions across query and catalog endpoints, retaining the last usable snapshot on a failed refresh.
- Regression tests, wheel installation verification and a gated GitHub Release.
- Integration pinned to the v0.2.0 gateway commit.

## v0.3.0

- Parsed corpus cache, structure-aware retrieval, native-text PDF support, deterministic browser demo and optional Qdrant/Ollama integration.
