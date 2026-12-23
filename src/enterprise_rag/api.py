"""Local demo API with persistent parsed document cache."""
from contextlib import asynccontextmanager
from importlib.resources import files
import os
import hashlib
from dataclasses import asdict
from .sample import sample_corpus
from pathlib import Path
from threading import Lock
from typing import Literal
from .ollama import Ollama
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from .retrieval import Index
from .answer import answer_question
from .store import CorpusStore

def refresh_index(app: FastAPI) -> dict:
    with app.state.refresh_lock:
        chunks, stats = app.state.store.refresh(app.state.corpus_root)
        # Readers capture one complete immutable index snapshot. No partial update.
        backend = os.getenv("RAG_RETRIEVER", "bm25")
        if backend == "bm25":
            index = Index(chunks)
        elif backend in {"qdrant-hash", "qdrant-ollama"}:
            from .qdrant_index import QdrantIndex
            vectorizer = Ollama(embedding_model=os.getenv("OLLAMA_EMBED_MODEL","nomic-embed-text")) if backend == "qdrant-ollama" else None
            index = QdrantIndex(chunks, vectorizer)
        else:
            raise ValueError("Unknown RAG_RETRIEVER")
        if os.getenv("RAG_RERANK")=="1":
            from .rerank import RerankedIndex
            index=RerankedIndex(index)
            backend += "+rerank"
        # IDs are content/location-derived; hash their ordered values to identify the
        # exact chunk snapshot independently of query or ranking model.
        revision = hashlib.sha256("\n".join(c.id for c in index.chunks).encode()).hexdigest()
        app.state.snapshot = (index, stats.to_dict(), app.state.store.documents(), backend, revision)
        return stats.to_dict()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.corpus_root = Path(os.getenv("CORPUS_DIR") or sample_corpus())
    app.state.store = CorpusStore(Path(os.getenv("CORPUS_DB", ".cache/corpus.sqlite3")))
    app.state.refresh_lock = Lock()
    refresh_index(app)
    yield

app = FastAPI(title="Enterprise RAG Platform", version="0.4.0", lifespan=lifespan)

class RetrievalQuery(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)

class Query(RetrievalQuery):
    mode: Literal["extractive","ollama","gateway"] = "extractive"

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    return files("enterprise_rag").joinpath("demo.html").read_text(encoding="utf-8")

@app.get("/health")
def health(request: Request) -> dict:
    index, stats, _, backend, revision = request.app.state.snapshot
    return {"status": "ok", "chunks": len(index.chunks), "documents": stats["documents"],
            "mode": backend, "corpus_revision": revision, "last_refresh": stats,
            "model_enabled": os.getenv("ENABLE_OLLAMA")=="1", "model": os.getenv("OLLAMA_CHAT_MODEL","qwen3:4b")}

@app.get("/documents")
def documents(request: Request) -> dict:
    _, stats, docs, _, revision = request.app.state.snapshot
    return {"documents": docs, "last_refresh": stats, "corpus_revision": revision}

@app.post("/refresh")
def refresh(request: Request) -> dict:
    try:
        return refresh_index(request.app)
    except (ValueError, OSError, UnicodeError, RuntimeError) as exc:
        # Deliberately keep the last usable snapshot. Avoid exposing filesystem paths.
        raise HTTPException(409, "Corpus refresh failed; the previous snapshot remains active.") from exc

@app.post("/retrieve")
def retrieve(query: RetrievalQuery, request: Request) -> dict:
    """Retrieve exact ranked chunks without running an LLM evidence selector."""
    if not query.question.strip():
        raise HTTPException(400,"Question must not be blank.")
    index, _, _, backend, revision = request.app.state.snapshot
    try:
        hits = index.search(query.question, query.k)
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(503,"Retrieval failed; no evidence returned.") from None
    return {"corpus_revision": revision, "retriever": backend,
            "hits": [{"rank": rank, **asdict(h.chunk), "score":h.score,
                      "lexical_score":h.lexical_score,"dense_score":h.dense_score}
                     for rank,h in enumerate(hits,1)]}

@app.post("/ask")
def ask(query: Query, request: Request) -> dict:
    try:
        index, _, _, _, revision = request.app.state.snapshot
        if query.mode=="ollama" and os.getenv("ENABLE_OLLAMA")!="1":
            raise HTTPException(503,"Local model is disabled; start Ollama and set ENABLE_OLLAMA=1.")
        selector=Ollama(chat_model=os.getenv("OLLAMA_CHAT_MODEL","qwen3:4b")) if query.mode=="ollama" else None
        if query.mode=="gateway":
            if os.getenv("ENABLE_GATEWAY")!="1":raise HTTPException(503,"Gateway is disabled.")
            from .gateway_client import GatewaySelector
            selector=GatewaySelector(os.environ.get("GATEWAY_TEAM_TOKEN",""))
        result=answer_question(query.question, index, selector=selector, k=query.k)
        if result.mode=="selector-error":
            raise HTTPException(502,"Local evidence selection failed; no answer was returned.")
        return {**result.to_dict(), "corpus_revision": revision}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
