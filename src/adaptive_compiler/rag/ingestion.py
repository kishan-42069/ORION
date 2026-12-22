"""Document ingestion and structure-aware chunking for the Adaptive RAG subsystem.

Supports Markdown, PDF, TXT, and HTML sources. Produces EvidenceChunk objects
ready for StorageAdapter.upsert_chunks_batch().
"""

from __future__ import annotations

import hashlib
import importlib
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from adaptive_compiler.domain.rag_models import EvidenceChunk

# ---------------------------------------------------------------------------
# Chunking configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkConfig:
    """Configurable parameters for the sliding-window chunker."""

    chunk_size: int = 512  # approximate token / word count per chunk
    overlap: int = 64  # overlap between consecutive chunks
    min_chunk_size: int = 1  # discard chunks smaller than this


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    """Split text into word-level tokens (whitespace split)."""
    return text.split()


def _sliding_chunks(tokens: list[str], cfg: ChunkConfig) -> list[str]:
    """Produce overlapping token windows from a flat token list."""
    chunks: list[str] = []
    step = max(1, cfg.chunk_size - cfg.overlap)
    start = 0
    while start < len(tokens):
        end = start + cfg.chunk_size
        window = tokens[start:end]
        if len(window) >= cfg.min_chunk_size:
            chunks.append(" ".join(window))
        start += step
    return chunks


def _make_chunk(
    text: str,
    document_id: str,
    source_path: str,
    section: str,
    page: int,
    index: int,
) -> EvidenceChunk:
    """Build an EvidenceChunk with deterministic SHA-256 ID."""
    raw = (text + document_id + section + str(page) + str(index)).encode()
    chunk_id = hashlib.sha256(raw).hexdigest()
    return EvidenceChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=text,
        metadata={
            "source_path": source_path,
            "section_header": section,
            "page_number": page,
            "chunk_index": index,
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )


# ---------------------------------------------------------------------------
# Per-format loaders
# ---------------------------------------------------------------------------


def _load_txt(path: Path) -> list[tuple[str, str, int]]:
    """Load TXT. Returns list of (text_block, section_header, page)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return [(text, "", 0)]


def _load_markdown(path: Path) -> list[tuple[str, str, int]]:
    """Load Markdown with header-aware splitting.

    Splits on ATX headers (# / ## / ###) and treats each section as a block.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    header_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
    sections: list[tuple[str, str, int]] = []
    matches = list(header_pattern.finditer(text))

    if not matches:
        return [(text, "", 0)]

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        header = m.group(2).strip()
        if body:
            sections.append((body, header, i))

    # Capture text before first header
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.insert(0, (preamble, "", 0))

    return sections


def _load_html(path: Path) -> list[tuple[str, str, int]]:
    """Load HTML using BeautifulSoup4 to strip tags and extract text blocks."""
    try:
        bs4_mod = importlib.import_module("bs4")
        beautiful_soup_cls: Any = bs4_mod.BeautifulSoup
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "beautifulsoup4 is required for HTML ingestion. "
            "Run: uv add beautifulsoup4"
        ) from exc

    html = path.read_text(encoding="utf-8", errors="replace")
    soup = beautiful_soup_cls(html, "html.parser")

    # Remove scripts and styles
    for tag in soup(["script", "style", "meta", "head"]):
        tag.decompose()

    sections: list[tuple[str, str, int]] = []
    current_header = ""
    current_body: list[str] = []
    page = 0

    for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "pre"]):
        name = tag.name
        text = tag.get_text(separator=" ", strip=True)
        if not text:
            continue
        if name in ("h1", "h2", "h3", "h4"):
            if current_body:
                sections.append((" ".join(current_body), current_header, page))
                page += 1
                current_body = []
            current_header = text
        else:
            current_body.append(text)

    if current_body:
        sections.append((" ".join(current_body), current_header, page))

    return (
        sections
        if sections
        else [(soup.get_text(separator=" ", strip=True), "", 0)]
    )


def _load_pdf(path: Path) -> list[tuple[str, str, int]]:
    """Load PDF page-by-page using pypdf."""
    try:
        pypdf_mod = importlib.import_module("pypdf")
        pdf_reader_cls: Any = pypdf_mod.PdfReader
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "pypdf is required for PDF ingestion. Run: uv add pypdf"
        ) from exc

    reader = pdf_reader_cls(str(path))
    pages: list[tuple[str, str, int]] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append((text, f"Page {i + 1}", i))
    return pages


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def ingest_document(
    path: Path | str,
    document_id: str | None = None,
    cfg: ChunkConfig | None = None,
) -> list[EvidenceChunk]:
    """Load, chunk, and return EvidenceChunk objects for a single document.

    Dispatches to the appropriate loader based on file extension.
    Each text section is further split using a sliding-window chunker.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    document_id = document_id or str(uuid.uuid5(uuid.NAMESPACE_URL, str(path)))
    cfg = cfg or ChunkConfig()
    source_path = str(path)

    suffix = path.suffix.lower()
    if suffix in (".md", ".markdown"):
        sections = _load_markdown(path)
    elif suffix == ".pdf":
        sections = _load_pdf(path)
    elif suffix in (".htm", ".html"):
        sections = _load_html(path)
    else:
        sections = _load_txt(path)

    chunks: list[EvidenceChunk] = []
    global_index = 0

    for text_block, header, page in sections:
        tokens = _tokenize(text_block)
        if len(tokens) <= cfg.chunk_size:
            # Section fits in a single chunk
            if len(tokens) >= cfg.min_chunk_size:
                chunks.append(
                    _make_chunk(
                        text_block,
                        document_id,
                        source_path,
                        header,
                        page,
                        global_index,
                    )
                )
                global_index += 1
        else:
            for sub_text in _sliding_chunks(tokens, cfg):
                chunks.append(
                    _make_chunk(
                        sub_text,
                        document_id,
                        source_path,
                        header,
                        page,
                        global_index,
                    )
                )
                global_index += 1

    return chunks


_STRUCTURAL_HEADER_RE = re.compile(
    r"^(?:#{1,4}\s+(.+)|(?:Section|Chapter|Appendix|Part)\s+[A-Za-z0-9\.]+(?:\s*[:\-—]\s*.+|\s+.+)?)$",
    re.IGNORECASE | re.MULTILINE,
)


def _split_inline_sections(text: str) -> list[tuple[str, str, int]]:
    """Split inline text on Markdown headings or Section/Chapter headings."""
    matches = list(_STRUCTURAL_HEADER_RE.finditer(text))
    if not matches:
        return [(text, "", 0)]

    sections: list[tuple[str, str, int]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((preamble, "", 0))

    for i, m in enumerate(matches):
        raw_header = (m.group(1) or m.group(0)).strip()
        # Keep the heading line in the body so keyword search matches both heading and content.
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((body, raw_header, i))

    return sections if sections else [(text, "", 0)]


def ingest_text(
    text: str,
    document_id: str,
    source_name: str = "inline",
    cfg: ChunkConfig | None = None,
) -> list[EvidenceChunk]:
    """Ingest a raw text string directly with section-aware splitting."""
    cfg = cfg or ChunkConfig()
    sections = _split_inline_sections(text)
    chunks: list[EvidenceChunk] = []
    global_index = 0

    for body, header, page in sections:
        tokens = _tokenize(body)
        if len(tokens) <= cfg.chunk_size:
            if len(tokens) >= cfg.min_chunk_size:
                chunks.append(
                    _make_chunk(body, document_id, source_name, header, page, global_index)
                )
                global_index += 1
        else:
            for sub_text in _sliding_chunks(tokens, cfg):
                chunks.append(
                    _make_chunk(sub_text, document_id, source_name, header, page, global_index)
                )
                global_index += 1

    return chunks
