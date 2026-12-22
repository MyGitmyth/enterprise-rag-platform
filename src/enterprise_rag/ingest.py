"""Deterministic, section-aware document ingestion with provenance."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re

@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str
    location: str
    text: str

def _id(source: str, section: str, location: str, text: str) -> str:
    return hashlib.sha256(f"{source}\n{section}\n{location}\n{text}".encode()).hexdigest()[:16]

def _chunk_lines(source: str, section: str, lines: list[tuple[int, str]],
                 limit: int, prefix: str = "lines") -> list[Chunk]:
    result = []
    batch: list[tuple[int, str]] = []
    size = 0
    def emit() -> None:
        if not batch:
            return
        body = "\n".join(t for _, t in batch).strip()
        if body:
            loc = f"{prefix} {batch[0][0]}-{batch[-1][0]}"
            result.append(Chunk(_id(source, section, loc, body), source, section, loc, body))
    for number, line in lines:
        # Long lines are segmented on words rather than silently truncated.
        words = line.split()
        pieces = [" ".join(words[i:i+limit]) for i in range(0,len(words),limit)] or [""]
        for piece in pieces:
            count = len(piece.split())
            if batch and size+count > limit:
                emit()
                batch = []
                size = 0
            batch.append((number,piece))
            size += count
    emit()
    return result

def markdown_chunks(source: str, text: str, limit: int = 180) -> list[Chunk]:
    if limit < 20:
        raise ValueError("chunk size must be at least 20 words")
    section = "Document"
    lines: list[tuple[int,str]] = []
    chunks: list[Chunk] = []
    fence = None
    for n, line in enumerate(text.splitlines(), 1):
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            char = marker.group(1)[0]
            if fence is None:
                fence = char
            elif fence == char:
                fence = None
        heading = re.match(r"^#{1,6}\s+(.+)$", line)
        if heading and fence is None:
            chunks.extend(_chunk_lines(source, section, lines, limit))
            lines = []
            section = heading.group(1).strip()
        else:
            lines.append((n,line))
    chunks.extend(_chunk_lines(source, section, lines, limit))
    return chunks

def load_corpus(root: Path, limit: int = 180) -> list[Chunk]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Corpus directory not found: {root}")
    chunks = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        source = path.relative_to(root).as_posix()
        suffix = path.suffix.lower()
        if suffix in (".md", ".txt"):
            chunks.extend(markdown_chunks(source, path.read_text(encoding="utf-8"), limit))
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise RuntimeError("Install the pdf extra to ingest PDFs") from exc
            for page_no, page in enumerate(PdfReader(path).pages, 1):
                body = page.extract_text() or ""
                chunks.extend(_chunk_lines(source, f"Page {page_no}", list(enumerate(body.splitlines(),1)),limit, f"page {page_no}, extracted lines"))
    if not chunks:
        raise ValueError("No readable text chunks in corpus")
    return chunks
