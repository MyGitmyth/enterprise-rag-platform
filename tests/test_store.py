import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from enterprise_rag.store import CorpusStore
from enterprise_rag.retrieval import Index

class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "corpus"
        self.root.mkdir()
        self.db = Path(self.tmp.name) / "cache.sqlite3"
        self.store = CorpusStore(self.db)
        (self.root / "a.md").write_text("# Leave\nEmployees accrue 18 days of leave.", encoding="utf-8")
        (self.root / "b.txt").write_text("Expense claims must be filed in 30 days.", encoding="utf-8")

    def test_cold_and_warm_refresh(self):
        chunks, stats = self.store.refresh(self.root)
        self.assertEqual((stats.added, stats.reused, stats.documents), (2, 0, 2))
        reopened = CorpusStore(self.db)
        with patch("enterprise_rag.store.parse_document", side_effect=AssertionError("must reuse unchanged payload")):
            warm, stats = reopened.refresh(self.root)
        self.assertEqual(stats.reused, 2)
        self.assertEqual(chunks, warm)

    def test_edit_reindexes_only_changed_document(self):
        old, _ = self.store.refresh(self.root)
        (self.root / "a.md").write_text("# Leave\nEmployees accrue 20 days of leave.", encoding="utf-8")
        chunks, stats = self.store.refresh(self.root)
        self.assertEqual((stats.updated, stats.reused), (1, 1))
        result = Index(chunks).search("employee accrue leave", 1)
        self.assertIn("20 days", result[0].chunk.text)
        self.assertNotEqual(old[0].id, chunks[0].id)

    def test_delete_removes_stale_chunks(self):
        self.store.refresh(self.root)
        (self.root / "b.txt").unlink()
        chunks, stats = self.store.refresh(self.root)
        self.assertEqual(stats.removed, 1)
        self.assertTrue(all(c.source == "a.md" for c in chunks))

    def test_new_document_is_indexed(self):
        self.store.refresh(self.root)
        (self.root / "new.md").write_text("# Travel\nHotel reimbursement is capped.", encoding="utf-8")
        chunks, stats = self.store.refresh(self.root)
        self.assertEqual(stats.added, 1)
        self.assertEqual(len(chunks), 3)

    def test_bad_document_rolls_back_entire_transaction(self):
        snapshot, _ = self.store.refresh(self.root)
        (self.root / "a.md").write_text("Changed text", encoding="utf-8")
        (self.root / "z.txt").write_bytes(b"\xff\xfe")
        with self.assertRaises(UnicodeError):
            self.store.refresh(self.root)
        self.assertEqual(snapshot, self.store.chunks())

    def test_empty_refresh_preserves_previous_snapshot(self):
        snapshot, _ = self.store.refresh(self.root)
        for file in self.root.iterdir():
            file.unlink()
        with self.assertRaises(ValueError):
            self.store.refresh(self.root)
        self.assertEqual(self.store.chunks(), snapshot)

    def test_chunk_limit_invalidation(self):
        self.store.refresh(self.root)
        _, stats = self.store.refresh(self.root, limit=40)
        self.assertEqual(stats.updated, 2)
        self.assertEqual(stats.reused, 0)

    def test_document_catalog_excludes_unsupported_files(self):
        (self.root / "not-supported.csv").write_text("name,value", encoding="utf-8")
        _, stats = self.store.refresh(self.root)
        self.assertEqual(stats.documents, 2)
        self.assertEqual([d["source"] for d in self.store.documents()], ["a.md", "b.txt"])

if __name__ == "__main__":
    unittest.main()
