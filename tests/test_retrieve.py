import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from enterprise_rag.sample import sample_corpus
from enterprise_rag.ingest import load_corpus
from fastapi.testclient import TestClient
from enterprise_rag.api import app

class RetrieveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"docs"
        self.root.mkdir()
        (self.root/"leave.md").write_text("# Annual leave\nFull-time employees accrue 18 days of annual paid leave per year.")
        self.env=patch.dict(os.environ,{"CORPUS_DIR":str(self.root),"CORPUS_DB":str(Path(self.tmp.name)/"cache.sqlite"),"RAG_RETRIEVER":"bm25","RAG_RERANK":"0"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_exact_chunks_and_matching_revision(self):
        with TestClient(app) as c:
            body={"question":"How many annual paid leave days accrue?","k":1}
            r=c.post("/retrieve",json=body)
            self.assertEqual(r.status_code,200,r.text)
            row=r.json()["hits"][0]
            self.assertEqual(row["rank"],1)
            self.assertEqual(row["source"],"leave.md")
            self.assertIn("18 days",row["text"])
            self.assertIn("lines",row["location"])
            a=c.post("/ask",json=body).json()
            self.assertEqual(a["corpus_revision"],r.json()["corpus_revision"])
            self.assertEqual(a["citations"][0]["chunk_id"],row["id"])
            self.assertIn(a["citations"][0]["quote"],row["text"])

    def test_revision_changes_only_when_snapshot_changes(self):
        with TestClient(app) as c:
            initial=c.get("/health").json()["corpus_revision"]
            self.assertEqual(c.post("/refresh").status_code,200)
            self.assertEqual(c.get("/health").json()["corpus_revision"],initial)
            (self.root/"leave.md").write_text("# Annual leave\nFull-time employees accrue 20 days of annual paid leave per year.")
            self.assertEqual(c.post("/refresh").status_code,200)
            self.assertNotEqual(c.get("/health").json()["corpus_revision"],initial)
            revision=c.get("/health").json()["corpus_revision"]
            (self.root/"leave.md").unlink()
            self.assertEqual(c.post("/refresh").status_code,409)
            r=c.post("/retrieve",json={"question":"annual paid leave"}).json()
            self.assertEqual(r["corpus_revision"],revision)
            self.assertIn("20 days",r["hits"][0]["text"])

    def test_empty_invalid_and_no_model_call(self):
        with patch("enterprise_rag.api.Ollama") as model, TestClient(app) as c:
            self.assertEqual(c.post("/retrieve",json={"question":"  "}).status_code,400)
            self.assertEqual(c.post("/retrieve",json={"question":"annual","k":21}).status_code,422)
            self.assertEqual(c.post("/retrieve",json={"question":"zzyzx"}).json()["hits"],[])
            self.assertFalse(model.called)

    def test_bundled_sample_matches_evaluation_corpus(self):
        root=Path(__file__).resolve().parents[1]/"data"/"policies"
        self.assertEqual(load_corpus(sample_corpus()),load_corpus(root))

    def test_cli_sample_outside_repo(self):
        env={**os.environ,"PYTHONPATH":str(Path(__file__).resolve().parents[1]/"src")}
        result=subprocess.run([sys.executable,"-m","enterprise_rag.cli","How many days of annual paid leave do full-time employees accrue?"],cwd=self.tmp.name,env=env,check=True,capture_output=True,text=True)
        self.assertIn("18 days",json.loads(result.stdout)["answer"])
