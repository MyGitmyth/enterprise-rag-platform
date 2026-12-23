## v0.4.0 — reusable evidence retrieval

- Install the wheel and run the CLI from any directory with the included fictional policy corpus.
- Query `POST /retrieve` for exact ranked chunks, provenance and score diagnostics without generative evidence selection.
- Compare corpus revisions across retrieval, answers, document catalog and health to identify the indexed snapshot.
- Try the [interactive demo](https://mygitmyth.github.io/MyGitmyth/demos/rag/); the browser demo is deterministic and uses no API keys.
- Hybrid Qdrant/Ollama retrieval and the shared gateway integration are audited separately in CI.

The small synthetic baseline is not a general accuracy guarantee. Existing 20-case diagnostic results: 13/13 source recall, 9/13 expected quotes, 3/7 correct negative abstentions. Exact substring validation does not establish relevance or entailment. The API is local-only; no authentication or public deployment included. Python packages are distributed here, not PyPI.
