"""BM25 retrieval and optional dense-vector reciprocal-rank fusion."""
from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Protocol
from .ingest import Chunk

STOP = set("a an the and or is are was were be been of for to from in on at with what which when where who why how can could should would i my me you your our us they their does do did it this that if about please tell give according policy".split())

def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+",text.lower()) if t not in STOP and len(t)>1]

class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    lexical_score: float
    dense_score: float | None

def cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        raise ValueError("Embedding dimensionality mismatch")
    norm = math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    return sum(x*y for x,y in zip(a,b))/norm if norm else 0.0

class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        self.chunks = chunks
        self.embedder = embedder
        self.tf = [Counter(tokens(f"{c.section} {c.text}")) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg_len = max(sum(self.lengths)/len(chunks), 1)
        self.df = Counter(word for tf in self.tf for word in tf)
        self.vectors = embedder.embed([f"{c.section}\n{c.text}" for c in chunks]) if embedder else None
        if self.vectors is not None and len(self.vectors) != len(chunks):
            raise ValueError("Embedding result count mismatch")

    def lexical(self, query: str) -> list[float]:
        scores = []
        for tf, length in zip(self.tf,self.lengths):
            score = 0.0
            for word in set(tokens(query)):
                n = tf[word]
                if n:
                    idf = math.log(1+(len(self.chunks)-self.df[word]+0.5)/(self.df[word]+0.5))
                    score += idf*n*2.5/(n+1.5*(0.25+0.75*length/self.avg_len))
            scores.append(score)
        return scores

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be positive")
        lex = self.lexical(query)
        lex_order = sorted((i for i,s in enumerate(lex) if s > 0), key=lambda i:(-lex[i],self.chunks[i].id))
        dense = None
        if self.embedder and self.vectors is not None:
            qvec = self.embedder.embed([query])[0]
            dense = [cosine(qvec,v) for v in self.vectors]
            dense_order = sorted((i for i,s in enumerate(dense) if s > 0),key=lambda i:(-dense[i],self.chunks[i].id))
            fused: dict[int,float] = {}
            for weight,ranking in ((1.2,lex_order),(1.0,dense_order)):
                for rank,idx in enumerate(ranking[:max(20,k)],1):
                    fused[idx] = fused.get(idx,0)+weight/(60+rank)
            order = sorted(fused,key=lambda i:(-fused[i],self.chunks[i].id))
            scores = fused
        else:
            order = lex_order
            scores = dict(enumerate(lex))
        return [Hit(self.chunks[i],scores[i],lex[i],dense[i] if dense is not None else None) for i in order[:k]]
