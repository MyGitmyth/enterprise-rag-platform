import io,json,unittest
from enterprise_rag.ingest import markdown_chunks
from enterprise_rag.retrieval import Index
from enterprise_rag.rerank import RerankedIndex
from enterprise_rag.gateway_client import GatewaySelector
from enterprise_rag.answer import answer_question

class StructuredTests(unittest.TestCase):
    def test_fence_and_table_preserve_source(self):
        text="# Policy\nIntro sentence.\n| Role | Days |\n| --- | --- |\n| Staff | 12 |\n\n```python\n# not a heading\n    print('ok')\n```\n## Other\nOther details"
        chunks=markdown_chunks("policy.md",text,20)
        table=next(c for c in chunks if "| Role" in c.text)
        self.assertIn("| Staff | 12 |",table.text)
        fence=next(c for c in chunks if "```python" in c.text)
        self.assertIn("    print",fence.text);self.assertEqual(fence.section,"Policy")
        self.assertEqual(fence.location,"lines 7-10")
        self.assertTrue(all(len(c.text.split())<=20 for c in chunks))
    def test_oversized_fence_bounded(self):
        chunks=markdown_chunks("x.md","```\n"+"word "*60+"\n```",20)
        self.assertGreater(len(chunks),1)
        self.assertTrue(all(len(c.text.split())<=20 for c in chunks))
    def test_rerank_returns_real_chunks_and_scores(self):
        chunks=markdown_chunks("x.md","# Leave\nAnnual paid leave is 12 weekdays.\n# Expense\nExpense claims require receipts.")
        index=RerankedIndex(Index(chunks))
        hits=index.search("annual paid leave",2)
        self.assertEqual(hits[0].chunk.section,"Leave")
        self.assertTrue(all(h.chunk in chunks for h in hits))
    def test_gateway_guard_rejects_invented_quote(self):
        chunks=markdown_chunks("x.md","# Leave\nAnnual paid leave is 12 weekdays.")
        def transport(req,timeout):
            self.assertTrue(req.full_url.endswith(":8088/v1/complete"))
            self.assertLessEqual(len(json.loads(req.data)["prompt"]),4000)
            self.assertTrue(json.loads(req.data)["json_mode"])
            return io.BytesIO(json.dumps({"status":"ok","text":json.dumps({"citations":[{"chunk_id":chunks[0].id,"quote":"100 weekdays"}]})}).encode())
        result=answer_question("annual paid leave",Index(chunks),GatewaySelector("fake",transport))
        self.assertEqual(result.status,"insufficient_evidence")
        self.assertEqual(result.mode,"gateway-evidence-selection")
