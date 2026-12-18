"""Stage 1 of the pipeline: load documents and split them into overlapping chunks.

Each chunk keeps (doc_id, page, chunk_id) so every answer can cite exactly where it came from.
"""
import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from app import config

SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass
class Chunk:
    chunk_id: str   # e.g. "transformer.txt::p1::c0"
    doc_id: str     # file name
    page: int       # 1-based page number (text files count as page 1)
    text: str

    def to_dict(self):
        return asdict(self)


def load_pages(path: Path):
    """Return a list of (page_number, text) for a PDF / TXT / MD file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix in (".txt", ".md"):
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
    raise ValueError(f"Unsupported file type: {suffix}")


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)      # join words hyphenated across lines (PDFs)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size=None, overlap=None):
    """Split on paragraph/sentence boundaries, packing pieces up to `size` characters,
    and carrying `overlap` characters into the next chunk so facts on a boundary aren't lost."""
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    # sentence-ish pieces
    pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n\n+", text) if p.strip()]
    chunks, current = [], ""
    for piece in pieces:
        if len(piece) > size:  # extremely long sentence: hard-split it
            for i in range(0, len(piece), size):
                sub = piece[i : i + size]
                if current:
                    chunks.append(current)
                    current = current[-overlap:] if overlap else ""
                current = (current + " " + sub).strip()
            continue
        if len(current) + len(piece) + 1 <= size:
            current = (current + " " + piece).strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap and current else ""
            # start the overlap at a word boundary
            if tail and " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = (tail + " " + piece).strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_document(path: Path, doc_id: str | None = None):
    doc_id = doc_id or path.name
    out = []
    for page_no, raw in load_pages(path):
        text = clean_text(raw)
        if not text:
            continue
        for i, piece in enumerate(split_text(text)):
            out.append(Chunk(f"{doc_id}::p{page_no}::c{i}", doc_id, page_no, piece))
    return out


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
