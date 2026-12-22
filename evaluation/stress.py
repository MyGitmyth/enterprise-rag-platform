"""Diagnostic challenge set; non-gating by design, never tune on these questions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from enterprise_rag.ingest import load_corpus
from enterprise_rag.retrieval import Index
from enterprise_rag.answer import answer_question

def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    questions = json.loads((root/"evaluation/stress_questions.json").read_text())
    index = Index(load_corpus(root/"data/policies"))
    rows = []
    for case in questions:
        result = answer_question(case["question"], index, k=3)
        sources = [h["source"] for h in result.retrieval]
        expected = case["source"]
        if expected is None:
            outcome = "correct_abstention" if result.status != "evidence_found" else "false_evidence"
        elif any(c.source == expected and case["quote_contains"].lower() in c.quote.lower() for c in result.citations):
            outcome = "correct_quote"
        elif expected not in sources:
            outcome = "retrieval_miss"
        elif result.status != "evidence_found":
            outcome = "missed_answer"
        else:
            outcome = "wrong_quote"
        rows.append({"id":case["id"],"category":case["category"],"question":case["question"],"expected_source":expected,
                     "expected_quote_contains":case.get("quote_contains"),"outcome":outcome,"retrieved_sources":sources,
                     "answer":result.answer,"citation_sources":[c.source for c in result.citations]})
    counts = Counter(row["outcome"] for row in rows)
    answerable = [row for row in rows if row["expected_source"]]
    negatives = [row for row in rows if row["expected_source"] is None]
    metrics = {"questions":len(rows),"answerable":len(answerable),"unanswerable":len(negatives),
               "recall_at_3":sum(row["expected_source"] in row["retrieved_sources"] for row in answerable)/len(answerable),
               "expected_quote_success":counts["correct_quote"]/len(answerable),
               "negative_abstention_rate":counts["correct_abstention"]/len(negatives),
               "outcomes":dict(sorted(counts.items())),"cases":rows}
    text = json.dumps(metrics,indent=2)
    if args.output:
        args.output.write_text(text+"\n")
    print(text)

if __name__ == "__main__":
    run()
