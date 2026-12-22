"""Local demo API; optional dependency, no external calls by default."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from .ingest import load_corpus
from .retrieval import Index
from .answer import answer_question

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.index = Index(load_corpus(Path(os.getenv("CORPUS_DIR","data/policies"))))
    yield

app=FastAPI(title="Enterprise RAG Platform",version="0.1.0",lifespan=lifespan)

class Query(BaseModel):
    question: str = Field(min_length=1,max_length=2000)
    k: int = Field(default=5,ge=1,le=20)

@app.get("/health")
def health(request:Request) -> dict:
    return {"status":"ok","chunks":len(request.app.state.index.chunks),"mode":"offline-bm25"}

@app.post("/ask")
def ask(query:Query,request:Request) -> dict:
    try:
        return answer_question(query.question,request.app.state.index,k=query.k).to_dict()
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
