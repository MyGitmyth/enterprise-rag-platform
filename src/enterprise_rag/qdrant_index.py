"""Real Qdrant local-mode vector retrieval plus BM25 reciprocal-rank fusion."""
from collections import Counter
import hashlib
import math
from threading import Lock
from qdrant_client import QdrantClient, models
from .retrieval import Index, Hit, tokens

class HashEmbedder:
    """Reproducible token-features for testing, NOT a semantic language model."""
    def __init__(self, size=512): self.size=size
    def embed(self, texts):
        result=[]
        for text in texts:
            v=[0.0]*self.size
            for token,n in Counter(tokens(text)).items():
                key=int.from_bytes(hashlib.blake2b(token.encode(),digest_size=8).digest(),"big")
                v[key % self.size] += math.log1p(n)
            norm=math.sqrt(sum(x*x for x in v))
            result.append([x/norm for x in v] if norm else v)
        return result

class QdrantIndex(Index):
    def __init__(self, chunks, embedder=None):
        super().__init__(chunks)  # only BM25 in the parent; vectors live in Qdrant
        self.vectorizer=embedder or HashEmbedder()
        vectors=self.vectorizer.embed([f"{c.section}\n{c.text}" for c in chunks])
        if len(vectors)!=len(chunks) or not vectors[0] or any(len(v)!=len(vectors[0]) or not all(math.isfinite(x) for x in v) for v in vectors):
            raise ValueError("Invalid embeddings")
        self.dimension=len(vectors[0])
        # FastAPI sync routes may run on different threads; serialize local access.
        self.client=QdrantClient(":memory:",force_disable_check_same_thread=True)
        self.lock=Lock()
        self.client.create_collection("corpus",vectors_config=models.VectorParams(size=self.dimension,distance=models.Distance.COSINE))
        self.client.upsert("corpus",points=[models.PointStruct(id=i,vector=v,payload={"chunk_id":c.id,"source":c.source}) for i,(c,v) in enumerate(zip(chunks,vectors))],wait=True)

    def search(self,query,k=5):
        if k<1: raise ValueError("k must be positive")
        lex=self.lexical(query)
        lexical=sorted((i for i,s in enumerate(lex) if s>0),key=lambda i:(-lex[i],self.chunks[i].id))
        vector=self.vectorizer.embed([query])[0]
        if len(vector)!=self.dimension or not all(math.isfinite(x) for x in vector): raise ValueError("Invalid query embedding")
        with self.lock:
            points=self.client.query_points("corpus",query=vector,limit=min(len(self.chunks),max(20,k)),with_payload=False).points if any(vector) else []
        dense={int(p.id):float(p.score) for p in points if p.score>0}
        dense_order=sorted(dense,key=lambda i:(-dense[i],self.chunks[i].id))
        fused={}
        for weight,ranked in ((1.2,lexical),(1.0,dense_order)):
            for rank,i in enumerate(ranked[:max(20,k)],1): fused[i]=fused.get(i,0)+weight/(60+rank)
        order=sorted(fused,key=lambda i:(-fused[i],self.chunks[i].id))
        return [Hit(self.chunks[i],fused[i],lex[i],dense.get(i)) for i in order[:k]]
