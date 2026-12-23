"""Real loopback model gateway shared by RAG and HR collaborators in CI."""
import json,os,tempfile
from pathlib import Path
from urllib.request import Request,urlopen
from enterprise_rag.ingest import load_corpus
from enterprise_rag.qdrant_index import QdrantIndex
from enterprise_rag.ollama import Ollama
from enterprise_rag.rerank import RerankedIndex
from enterprise_rag.answer import answer_question
from enterprise_rag.gateway_client import GatewaySelector
from agentic_assistant.collaboration import Collaboration
from agentic_assistant.gateway_client import GatewayAdvisory

def usage(token):
    req=Request("http://127.0.0.1:8088/v1/usage",headers={"Authorization":"Bearer "+token})
    with urlopen(req,timeout=10) as response:return json.load(response)

def main():
    token=os.environ["GATEWAY_TEAM_TOKEN"]
    root=Path(__file__).resolve().parents[1]
    index=RerankedIndex(QdrantIndex(load_corpus(root/"data/policies"),Ollama()))
    before=usage(token)
    result=answer_question("How many annual paid leave days accrue?",index,GatewaySelector(token),k=3)
    assert result.retrieval
    for citation in result.citations:
        assert any(c.id==citation.chunk_id and citation.quote in c.text for c in index.chunks)
    after_rag=usage(token)
    assert after_rag["attempts"]>before["attempts"],after_rag
    with tempfile.TemporaryDirectory() as d:
        c=Collaboration(Path(d)/"hr.sqlite",GatewayAdvisory(token))
        task=c.create("employee-1","Request leave 2027-01-25 to 2027-01-27")["task_id"]
        for _ in range(3): state=c.advance("employee-1",task)
        assert state["phase"]=="confirmation",state
        assert all(a["advisory"]["mode"]=="gateway" for a in state["handoffs"] if "advisory" in a),state
        assert not c.workflow.run("employee-1","my requests")["requests"]
        final=c.advance("employee-1",task,confirm=True)
        assert final["result"]["status"]=="pending_approval"
        after=usage(token)
        assert after["attempts"]>=after_rag["attempts"]+2
        report={"real_embeddings":"nomic-embed-text","vector_backend":"Qdrant local mode","gateway_usage":after,
                "rag_result":result.to_dict(),"collaboration":final}
        Path("live-integration.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
if __name__=="__main__":main()
