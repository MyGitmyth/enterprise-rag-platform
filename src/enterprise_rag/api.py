"""Local demo API with persistent parsed document cache."""
from contextlib import asynccontextmanager
from importlib.resources import files
import os
from pathlib import Path
from threading import Lock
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
        index = Index(chunks)
        app.state.snapshot = (index, stats.to_dict(), app.state.store.documents())
        return stats.to_dict()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.corpus_root = Path(os.getenv("CORPUS_DIR", "data/policies"))
    app.state.store = CorpusStore(Path(os.getenv("CORPUS_DB", ".cache/corpus.sqlite3")))
    app.state.refresh_lock = Lock()
    refresh_index(app)
    yield

app = FastAPI(title="Enterprise RAG Platform", version="0.2.0", lifespan=lifespan)

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    return files("enterprise_rag").joinpath("demo.html").read_text(encoding="utf-8")

@app.get("/health")
def health(request: Request) -> dict:
    index, stats, _ = request.app.state.snapshot
    return {"status": "ok", "chunks": len(index.chunks), "documents": stats["documents"],
            "mode": "offline-bm25", "last_refresh": stats}

@app.get("/documents")
def documents(request: Request) -> dict:
    _, stats, docs = request.app.state.snapshot
    return {"documents": docs, "last_refresh": stats}

@app.post("/refresh")
def refresh(request: Request) -> dict:
    try:
        return refresh_index(request.app)
    except (ValueError, OSError, UnicodeError, RuntimeError) as exc:
        # Deliberately keep the last usable snapshot. Avoid exposing filesystem paths.
        raise HTTPException(409, "Corpus refresh failed; the previous snapshot remains active.") from exc

@app.post("/ask")
def ask(query: Query, request: Request) -> dict:
    try:
        index, _, _ = request.app.state.snapshot
        return answer_question(query.question, index, k=query.k).to_dict()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
