import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
try:
    from fastapi.testclient import TestClient
    from enterprise_rag.api import app
    HAS_API=True
except ImportError:
    HAS_API=False

@unittest.skipUnless(HAS_API,"API extra not installed")
class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "docs"
        self.root.mkdir()
        (self.root/"leave.md").write_text("# Annual leave\nFull-time employees accrue 18 days of annual paid leave per year.")
        self.env = patch.dict(os.environ, {"CORPUS_DIR":str(self.root),"CORPUS_DB":str(Path(self.tmp.name)/"cache.sqlite3")})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_health(self):
        with TestClient(app) as client:
            result = client.get("/health").json()
            self.assertEqual(result["status"],"ok")
            self.assertEqual(result["documents"],1)

    def test_ask(self):
        with TestClient(app) as client:
            response=client.post("/ask",json={"question":"How many annual paid leave days accrue?"})
            self.assertEqual(response.status_code,200)
            self.assertIn("18 days",response.json()["answer"])

    def test_invalid(self):
        with TestClient(app) as client:
            self.assertEqual(client.post("/ask",json={"question":"","k":0}).status_code,422)

    def test_home_and_catalog(self):
        with TestClient(app) as client:
            self.assertIn("Ask your enterprise documents",client.get("/").text)
            self.assertEqual(client.get("/documents").json()["documents"][0]["source"],"leave.md")

    def test_refresh_rebuilds_snapshot(self):
        with TestClient(app) as client:
            (self.root/"leave.md").write_text("# Annual leave\nFull-time employees accrue 20 days of annual paid leave per year.")
            self.assertEqual(client.post("/refresh").json()["updated"],1)
            response = client.post("/ask",json={"question":"How many annual paid leave days accrue?"})
            self.assertIn("20 days",response.json()["answer"])

    def test_failed_refresh_keeps_previous_index(self):
        with TestClient(app) as client:
            (self.root/"leave.md").unlink()
            self.assertEqual(client.post("/refresh").status_code,409)
            self.assertIn("18 days",client.post("/ask",json={"question":"How many annual paid leave days accrue?"}).json()["answer"])

    def test_warm_api_startup(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["last_refresh"]["added"],1)
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["last_refresh"]["reused"],1)
    def test_model_disabled_and_transport_error(self):
        with patch.dict(os.environ,{"ENABLE_OLLAMA":"0"}),TestClient(app) as client:
            self.assertEqual(client.post("/ask",json={"question":"annual leave","mode":"ollama"}).status_code,503)
        with patch.dict(os.environ,{"ENABLE_OLLAMA":"1"}),patch("enterprise_rag.api.Ollama") as model,TestClient(app) as client:
            model.return_value.chat.side_effect=OSError("offline")
            self.assertEqual(client.post("/ask",json={"question":"annual leave","mode":"ollama"}).status_code,502)
