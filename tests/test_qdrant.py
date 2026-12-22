import unittest, tempfile, os
from importlib.util import find_spec
from pathlib import Path
from enterprise_rag.ingest import Chunk
from enterprise_rag.answer import answer_question
@unittest.skipUnless(find_spec("qdrant_client"),"optional Qdrant extra")
class QdrantTests(unittest.TestCase):
    def test_true_vector_search_and_grounding(self):
        from enterprise_rag.qdrant_index import QdrantIndex, HashEmbedder
        chunks=[Chunk("a","leave.md","Leave","lines 1-1","Employees accrue 20 annual paid leave days."),
                Chunk("b","security.md","Security","lines 1-1","Security incidents must be reported immediately.")]
        index=QdrantIndex(chunks,HashEmbedder())
        self.assertEqual(index.client.count("corpus",exact=True).count,2)
        hits=index.search("annual paid leave days")
        self.assertEqual(hits[0].chunk.id,"a")
        self.assertGreater(hits[0].dense_score,0)
        ans=answer_question("How many annual paid leave days?",index)
        self.assertEqual(ans.citations[0].chunk_id,"a")
        self.assertIn(ans.citations[0].quote,chunks[0].text)
        self.assertEqual(index.search("the and"),[])
    def test_api_snapshot(self):
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from enterprise_rag.api import app
        with tempfile.TemporaryDirectory() as t, patch.dict(os.environ,{"RAG_RETRIEVER":"qdrant-hash","CORPUS_DB":str(Path(t)/"cache.sqlite")}):
            with TestClient(app) as c:
                self.assertEqual(c.get("/health").json()["mode"],"qdrant-hash")
                result=c.post("/ask",json={"question":"How many annual paid leave days accrue?"})
                self.assertEqual(result.status_code,200)
                self.assertTrue(result.json()["citations"])
                self.assertEqual(c.post("/refresh").status_code,200)
