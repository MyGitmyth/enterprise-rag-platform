"""Measure baseline vs optional reranker on unchanged challenge questions."""
import argparse,json
from pathlib import Path
from time import perf_counter
from statistics import median
from enterprise_rag.ingest import load_corpus
from enterprise_rag.retrieval import Index
from enterprise_rag.rerank import RerankedIndex
from enterprise_rag.answer import answer_question

def evaluate(index,cases):
    rows=[]
    for case in cases:
        start=perf_counter()
        result=answer_question(case["question"],index,k=3)
        gold=case["source"]
        rows.append({"id":case.get("id",case["question"]),"answerable":gold is not None,
                     "recall":gold in [h["source"] for h in result.retrieval] if gold else None,
                     "correct":any(c.source==gold and case["quote_contains"].lower() in c.quote.lower() for c in result.citations) if gold else result.status=="insufficient_evidence",
                     "latency_ms":round((perf_counter()-start)*1000,3),"status":result.status})
    positives=[r for r in rows if r["answerable"]];negatives=[r for r in rows if not r["answerable"]]
    return {"cases":len(rows),"recall_at_3":sum(r["recall"] for r in positives)/len(positives),
            "quote_success":sum(r["correct"] for r in positives)/len(positives),
            "abstention":sum(r["correct"] for r in negatives)/len(negatives),
            "median_latency_ms":median(r["latency_ms"] for r in rows),"rows":rows}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--semantic",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    chunks=load_corpus(root/"data/policies")
    cases=json.loads((root/"evaluation/stress_questions.json").read_text())
    bm25=Index(chunks)
    result={"dataset":"unchanged 20-case challenge set","bm25":evaluate(bm25,cases),"bm25_rerank":evaluate(RerankedIndex(bm25),cases)}
    if args.semantic:
        from enterprise_rag.ollama import Ollama
        from enterprise_rag.qdrant_index import QdrantIndex
        hybrid=QdrantIndex(chunks,Ollama())
        result.update(qdrant_ollama=evaluate(hybrid,cases),hybrid_rerank=evaluate(RerankedIndex(hybrid),cases))
    body=json.dumps(result,indent=2)
    if args.output:args.output.write_text(body+"\n")
    print(body)
if __name__=="__main__":main()
