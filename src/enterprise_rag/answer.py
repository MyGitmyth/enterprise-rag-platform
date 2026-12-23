"""Citation-first responses: no unsupported free-form model answers."""
from dataclasses import asdict, dataclass
from typing import Protocol
import re
from .retrieval import Index, Hit, tokens

class EvidenceSelector(Protocol):
    def chat(self,question:str,evidence:list[dict]) -> dict: ...

@dataclass(frozen=True)
class Citation:
    chunk_id: str
    source: str
    section: str
    location: str
    quote: str

@dataclass(frozen=True)
class Answer:
    status: str
    answer: str
    citations: list[Citation]
    retrieval: list[dict]
    mode: str

    def to_dict(self) -> dict:
        return asdict(self)

def _citation(hit: Hit, quote:str) -> Citation:
    c=hit.chunk
    return Citation(c.id,c.source,c.section,c.location,quote)

def validate_citations(payload:dict,hits:list[Hit]) -> list[Citation]:
    available = {h.chunk.id:h for h in hits}
    citations=[]
    if not isinstance(payload,dict) or not isinstance(payload.get("citations"),list):
        return citations
    for item in payload["citations"][:3]:
        if not isinstance(item,dict):
            continue
        cid,quote=item.get("chunk_id"),item.get("quote")
        if isinstance(cid,str) and cid in available and isinstance(quote,str) and quote.strip() and quote in available[cid].chunk.text:
            citation=_citation(available[cid],quote)
            if citation not in citations:
                citations.append(citation)
    return citations

def _extract(question:str,hits:list[Hit]) -> list[Citation]:
    query=set(tokens(question))
    if not query:
        return []
    candidates=[]
    for hit in hits:
        for segment in re.split(r"(?<=[.!?])\s+|\n+",hit.chunk.text):
            quote=segment.strip()
            overlap=len(query & set(tokens(quote)))
            if overlap >= (1 if len(query)==1 else 2):
                candidates.append((overlap,hit.score,quote,hit))
    candidates.sort(key=lambda x:(-x[0],-x[1],x[2]))
    if not candidates:
        return []
    # Return one best matching passage. Heuristic is intentionally conservative, not entailment.
    _,_,quote,hit=candidates[0]
    return [_citation(hit,quote)]

def answer_question(question:str,index:Index,selector:EvidenceSelector|None=None,k:int=5) -> Answer:
    if not question.strip() or len(question)>2000:
        raise ValueError("Question must contain 1–2000 characters")
    hits=index.search(question,k)
    diagnostics=[{"chunk_id":h.chunk.id,"source":h.chunk.source,"score":round(h.score,5),"lexical_score":round(h.lexical_score,5),"dense_score":h.dense_score} for h in hits]
    mode="extractive"
    if selector and hits:
        mode=getattr(selector,"mode","ollama-evidence-selection")
        try:
            payload=selector.chat(question,[{"chunk_id":h.chunk.id,"section":h.chunk.section,"text":h.chunk.text} for h in hits])
            citations=validate_citations(payload,hits)
        except (ValueError,KeyError,TypeError,OSError):
            citations=[]
            mode="selector-error"
    else:
        citations=_extract(question,hits)
    if not citations:
        return Answer("insufficient_evidence","No sufficiently relevant verified passage was found.",[],diagnostics,mode)
    answer="\n".join(f'[{i}] {c.quote}' for i,c in enumerate(citations,1))
    return Answer("evidence_found",answer,citations,diagnostics,mode)
