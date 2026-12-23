"""CLI for a reproducible, zero-credential local demo."""
import argparse
import json
from pathlib import Path
from .ingest import load_corpus
from .retrieval import Index
from .answer import answer_question
from .ollama import Ollama
from .sample import sample_corpus

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--corpus",type=Path,default=sample_corpus(),help="Directory of your own Markdown, text or PDF documents; defaults to the bundled fictional corpus")
    parser.add_argument("--ollama",action="store_true",help="Use local dense embeddings and evidence selection")
    parser.add_argument("--embedding-model",default="nomic-embed-text")
    parser.add_argument("--chat-model",default="qwen3:4b")
    parser.add_argument("--top-k",type=int,default=5,choices=range(1,21),metavar="1-20")
    args=parser.parse_args()
    model=Ollama(embedding_model=args.embedding_model,chat_model=args.chat_model) if args.ollama else None
    result=answer_question(args.question,Index(load_corpus(args.corpus),model),model,args.top_k)
    print(json.dumps(result.to_dict(),indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
