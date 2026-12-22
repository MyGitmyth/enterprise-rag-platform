"""SQLite-backed, content-addressed corpus cache with atomic refreshes."""
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import sqlite3
from .ingest import Chunk, document_paths, parse_document

PARSER_VERSION = 1

@dataclass(frozen=True)
class RefreshStats:
    added: int
    updated: int
    reused: int
    removed: int
    documents: int
    chunks: int

    def to_dict(self) -> dict:
        return asdict(self)

class CorpusStore:
    """Stores parsed chunks, not the live ranking index or model embeddings."""
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    source TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    parser_version INTEGER NOT NULL,
                    chunk_limit INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    source TEXT NOT NULL REFERENCES documents(source) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    id TEXT NOT NULL,
                    section TEXT NOT NULL,
                    location TEXT NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (source, ordinal)
                );
            """)
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _chunks(connection: sqlite3.Connection) -> list[Chunk]:
        return [Chunk(row["id"], row["source"], row["section"], row["location"], row["text"])
                for row in connection.execute("SELECT * FROM chunks ORDER BY source, ordinal")]

    def chunks(self) -> list[Chunk]:
        connection = self._connect()
        try:
            return self._chunks(connection)
        finally:
            connection.close()

    def documents(self) -> list[dict]:
        connection = self._connect()
        try:
            return [dict(row) for row in connection.execute("""
                SELECT d.source, d.size_bytes, count(c.ordinal) AS chunks
                FROM documents d LEFT JOIN chunks c ON d.source = c.source
                GROUP BY d.source ORDER BY d.source
            """)]
        finally:
            connection.close()

    def refresh(self, root: Path, limit: int = 180) -> tuple[list[Chunk], RefreshStats]:
        """Apply inserts, edits and removals in one SQLite transaction.

        Parsing an invalid document aborts the entire refresh, leaving the
        previous committed snapshot intact. Database contents include original
        text; keep the cache private for any non-public corpus.
        """
        if limit < 20:
            raise ValueError("chunk size must be at least 20 words")
        root = root.resolve()
        paths = document_paths(root)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = {row["source"]: row for row in connection.execute("SELECT * FROM documents")}
            seen: set[str] = set()
            added = updated = reused = 0
            for path in paths:
                source = path.relative_to(root).as_posix()
                payload = path.read_bytes()
                digest = hashlib.sha256(payload).hexdigest()
                seen.add(source)
                old = existing.get(source)
                if old and (old["fingerprint"], old["parser_version"], old["chunk_limit"]) == (digest, PARSER_VERSION, limit):
                    reused += 1
                    continue
                chunks = parse_document(source, payload, limit)
                if old:
                    updated += 1
                    connection.execute("DELETE FROM documents WHERE source=?", (source,))
                else:
                    added += 1
                connection.execute("INSERT INTO documents VALUES (?,?,?,?,?)",
                                   (source, digest, PARSER_VERSION, limit, len(payload)))
                connection.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                                       [(source, n, c.id, c.section, c.location, c.text)
                                        for n, c in enumerate(chunks)])
            removed = set(existing) - seen
            connection.executemany("DELETE FROM documents WHERE source=?", [(x,) for x in removed])
            snapshot = self._chunks(connection)
            if not snapshot:
                raise ValueError("No readable text chunks in corpus")
            stats = RefreshStats(added, updated, reused, len(removed), len(seen), len(snapshot))
            connection.commit()
            return snapshot, stats
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
