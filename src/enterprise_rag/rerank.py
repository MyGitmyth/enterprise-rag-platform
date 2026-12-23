"""Bounded second-stage ranking over a BM25 or hybrid candidate pool."""
from .retrieval import Hit, tokens

class RerankedIndex:
    """Coverage and ordered query bigrams, combined with first-stage rank.

    This is a transparent lexical reranker, not a trained cross-encoder. Scores
    are not relevance probabilities, and dense-only candidates remain eligible.
    """
    def __init__(self, index):
        self.index=index
        self.chunks=index.chunks

    def search(self, query, k=5):
        if not 1 <= k <= 100:raise ValueError("Invalid k")
        candidates=self.index.search(query,min(max(20,k*3),100))
        q=tokens(query); terms=set(q)
        pairs=set(zip(q,q[1:]))
        scored=[]
        for rank,hit in enumerate(candidates,1):
            words=tokens(hit.chunk.section+" "+hit.chunk.text)
            coverage=len(terms & set(words))/max(1,len(terms))
            phrase=len(pairs & set(zip(words,words[1:])))/max(1,len(pairs))
            score=.55/(rank**.5)+.35*coverage+.10*phrase
            scored.append(Hit(hit.chunk,score,hit.lexical_score,hit.dense_score))
        return sorted(scored,key=lambda h:(-h.score,h.chunk.id))[:k]
