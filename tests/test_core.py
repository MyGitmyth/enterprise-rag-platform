import tempfile
import unittest
from pathlib import Path
from enterprise_rag.ingest import markdown_chunks,load_corpus
from enterprise_rag.retrieval import Index,cosine
from enterprise_rag.answer import answer_question,validate_citations
from enterprise_rag.ollama import Ollama

CORPUS=Path(__file__).resolve().parents[1]/"data/policies"

class FakeEmbedder:
    def embed(self,texts):
        return [[1.0,0.0] if "leave" in t.lower() else [0.0,1.0] for t in texts]

class FakeSelector:
    def __init__(self,payload): self.payload=payload
    def chat(self,question,evidence): return self.payload

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index=Index(load_corpus(CORPUS))

    def test_heading_and_provenance(self):
        c=markdown_chunks("a.md","# First\nEvidence one.\n## Second\nEvidence two.")
        self.assertEqual([x.section for x in c],["First","Second"])
        self.assertEqual(c[1].location,"lines 4-4")
        self.assertEqual(c,markdown_chunks("a.md","# First\nEvidence one.\n## Second\nEvidence two."))

    def test_fenced_heading_not_section(self):
        c=markdown_chunks("a.md","# Main\n```\n# not a heading\n```\nEvidence")
        self.assertEqual([x.section for x in c],["Main","Main"])
        self.assertIn("# not a heading",c[0].text)
        self.assertEqual(c[1].text,"Evidence")

    def test_long_line_preserved(self):
        words=[f"word{i}" for i in range(80)]
        chunks=markdown_chunks("a.md"," ".join(words),20)
        self.assertEqual(len(chunks),4)
        self.assertEqual(" ".join(x.text for x in chunks).split(),words)

    def test_empty_corpus(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError): load_corpus(Path(d))

    def test_retrieval(self):
        hits=self.index.search("annual paid leave",3)
        self.assertEqual(hits[0].chunk.source,"leave.md")
        self.assertGreater(hits[0].lexical_score,0)

    def test_exact_evidence(self):
        result=answer_question("How many annual paid leave days accrue?",self.index)
        self.assertEqual(result.status,"evidence_found")
        self.assertIn("18 days",result.answer)
        self.assertTrue(all(c.quote in next(x.text for x in self.index.chunks if x.id==c.chunk_id) for c in result.citations))

    def test_abstention(self):
        self.assertEqual(answer_question("cafeteria lunch menu?",self.index).status,"insufficient_evidence")

    def test_invalid_question(self):
        with self.assertRaises(ValueError): answer_question(" ",self.index)

    def test_dense_fusion(self):
        index=Index(load_corpus(CORPUS),FakeEmbedder())
        hits=index.search("leave",3)
        self.assertEqual(hits[0].chunk.source,"leave.md")
        self.assertEqual(hits[0].dense_score,1)

    def test_mismatched_vectors(self):
        with self.assertRaises(ValueError): cosine([1,2],[1])

    def test_reject_fabricated_citation(self):
        hits=self.index.search("leave",3)
        payload={"citations":[{"chunk_id":hits[0].chunk.id,"quote":"99 vacation days"}]}
        self.assertEqual(validate_citations(payload,hits),[])
        self.assertEqual(answer_question("leave",self.index,FakeSelector(payload)).status,"insufficient_evidence")

    def test_reject_unretrieved_chunk(self):
        hits=self.index.search("leave",1)
        self.assertEqual(validate_citations({"citations":[{"chunk_id":"fake","quote":"anything"}]},hits),[])

    def test_accept_exact_quote(self):
        hits=self.index.search("leave",3)
        text=hits[0].chunk.text
        result=answer_question("leave",self.index,FakeSelector({"citations":[{"chunk_id":hits[0].chunk.id,"quote":text}]}))
        self.assertEqual(result.status,"evidence_found")

    def test_nonlocal_ollama_rejected(self):
        with self.assertRaises(ValueError): Ollama("https://example.com")

if __name__=="__main__":
    unittest.main()
