"""Measure deterministic corpus behavior; small illustrative benchmark, not a general accuracy claim."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from statistics import median
from enterprise_rag.ingest import load_corpus
from enterprise_rag.retrieval import Index
from enterprise_rag.answer import answer_question

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    cases=json.loads((root/"evaluation/questions.json").read_text())
    index=Index(load_corpus(root/"data/policies"))
    rows=[]
    for case in cases:
        start=perf_counter()
        result=answer_question(case["question"],index,k=3)
        duration=(perf_counter()-start)*1000
        gold=case["source"]
        retrieved=[h["source"] for h in result.retrieval]
        quote_match=gold is not None and any(c.source==gold and case["quote_contains"].lower() in c.quote.lower() for c in result.citations)
        rows.append({"question":case["question"],"expected_source":gold,
                     "recall_at_3":gold in retrieved if gold else None,
                     "top_1":bool(retrieved and gold==retrieved[0]) if gold else None,
                     "correct":quote_match if gold else result.status=="insufficient_evidence",
                     "status":result.status,"retrieved":retrieved,"answer":result.answer,
                     "latency_ms":round(duration,3)})
    answerable=[x for x in rows if x["expected_source"]]
    unanswerable=[x for x in rows if not x["expected_source"]]
    output={"corpus_chunks":len(index.chunks),"questions":len(rows),
            "answerable":len(answerable),"unanswerable":len(unanswerable),
            "source_recall_at_3":sum(x["recall_at_3"] for x in answerable)/len(answerable),
            "source_top_1":sum(x["top_1"] for x in answerable)/len(answerable),
            "exact_expected_quote_success":sum(x["correct"] for x in answerable)/len(answerable),
            "unanswerable_abstention_rate":sum(x["correct"] for x in unanswerable)/len(unanswerable),
            "median_latency_ms":median(x["latency_ms"] for x in rows),
            "cases":rows}
    text=json.dumps(output,indent=2)
    if args.output:
        args.output.write_text(text+"\n")
    print(text)
    if not all(x["correct"] for x in rows):
        raise SystemExit(1)

if __name__=="__main__":
    run()
