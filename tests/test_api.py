import unittest
try:
    from fastapi.testclient import TestClient
    from enterprise_rag.api import app
    HAS_API=True
except ImportError:
    HAS_API=False

@unittest.skipUnless(HAS_API,"API extra not installed")
class APITests(unittest.TestCase):
    def test_health(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["status"],"ok")
    def test_ask(self):
        with TestClient(app) as client:
            response=client.post("/ask",json={"question":"How many annual paid leave days accrue?"})
            self.assertEqual(response.status_code,200)
            self.assertIn("18 days",response.json()["answer"])
    def test_invalid(self):
        with TestClient(app) as client:
            self.assertEqual(client.post("/ask",json={"question":"","k":0}).status_code,422)
