"""Deterministic, section-aware document ingestion with provenance."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
from io import BytesIO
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
    block: list[tuple[int,str]] = []
    kind = None
    fence = None

    def flush_lines():
        nonlocal lines
        chunks.extend(_chunk_lines(source,section,lines,limit))
        lines = []

    def flush_block():
        nonlocal block,kind
        if block:
            # Keep complete short tables and fences together, retaining literal
            # whitespace and exact lines. Oversized blocks use bounded splitting.
            body = "\n".join(t for _,t in block).strip()
            if len(body.split()) <= limit and body:
                loc = f"lines {block[0][0]}-{block[-1][0]}"
                chunks.append(Chunk(_id(source,section,loc,body),source,section,loc,body))
            else:
                chunks.extend(_chunk_lines(source,section,block,limit))
        block,kind = [],None

    for n,line in enumerate(text.splitlines(),1):
        marker = re.match(r"^\s*(`{3,}|~{3,})(.*)$",line)
        if kind == "fence":
            block.append((n,line))
            if marker and marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence) and not marker.group(2).strip():
                flush_block()
                fence = None
            continue
        table = "|" in line and line.strip().startswith("|")
        if kind == "table" and not table:
            flush_block()
        if marker:
            flush_lines()
            kind,fence = "fence",marker.group(1)
            block.append((n,line))
            continue
        if table:
            if kind != "table":
                flush_lines()
                kind = "table"
            block.append((n,line))
            continue
        heading = re.match(r"^#{1,6}\s+(.+)$",line)
        if heading:
            flush_lines()
            section = heading.group(1).strip()
        else:
            lines.append((n,line))
    flush_block()
    flush_lines()
    return chunks

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}

def document_paths(root: Path) -> list[Path]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Corpus directory not found: {root}")
    return sorted(path for path in root.rglob("*")
                  if path.is_file() and not path.is_symlink()
                  and path.suffix.lower() in SUPPORTED_SUFFIXES)

def parse_document(source: str, payload: bytes, limit: int = 180) -> list[Chunk]:
    """Parse the same bytes used for the content fingerprint."""
    if limit < 20:
        raise ValueError("chunk size must be at least 20 words")
    suffix = Path(source).suffix.lower()
    if suffix in (".md", ".txt"):
        return markdown_chunks(source, payload.decode("utf-8"), limit)
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install the pdf extra to ingest PDFs") from exc
        chunks = []
        for page_no, page in enumerate(PdfReader(BytesIO(payload)).pages, 1):
            body = page.extract_text() or ""
            chunks.extend(_chunk_lines(source, f"Page {page_no}",
                                       list(enumerate(body.splitlines(), 1)), limit,
                                       f"page {page_no}, extracted lines"))
        return chunks
    raise ValueError(f"Unsupported document format: {suffix}")

def load_corpus(root: Path, limit: int = 180) -> list[Chunk]:
    root = root.resolve()
    chunks = []
    for path in document_paths(root):
        chunks.extend(parse_document(path.relative_to(root).as_posix(), path.read_bytes(), limit))
    if not chunks:
        raise ValueError("No readable text chunks in corpus")
    return chunks
