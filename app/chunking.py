"""Chunking with overlap + metadata.

Strategy
--------
1. Split the document into sections by Markdown headings (``#``..``######``);
   text before the first heading is the ``(intro)`` section.
2. Inside a section, split into sentences, then greedily pack sentences into
   chunks of at most ``chunk_size`` words.
3. The next chunk re-includes the last ``overlap`` words of the previous one,
   so a fact that straddles a boundary is still retrievable whole.
4. A single sentence longer than ``chunk_size`` is hard-split by words
   (still with overlap) so no chunk ever exceeds the budget by much.

Every chunk carries provenance metadata (doc id, title, source, section,
chunk index, char offsets) — that metadata is what citations point at.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[^\W\d_]|\d|[\"'“‘])")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    word_count: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def make_doc_id(title: str, content: str) -> str:
    digest = hashlib.sha256(f"{title}\n{content}".encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "doc"
    return f"{slug}-{digest}"


def split_sections(content: str) -> list[tuple[str, str, int]]:
    """Return [(section_title, section_text, char_offset), ...]."""
    matches = list(_HEADING_RE.finditer(content))
    if not matches:
        return [("(intro)", content.strip(), 0)] if content.strip() else []
    sections: list[tuple[str, str, int]] = []
    if matches[0].start() > 0 and content[: matches[0].start()].strip():
        sections.append(("(intro)", content[: matches[0].start()].strip(), 0))
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        body = content[start:end].strip()
        if body:
            sections.append((m.group(2).strip(), body, start))
    return sections


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def _pack(sentences: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily pack sentences into <=chunk_size-word chunks with overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> list[str]:
        """Emit current chunk; return the overlap tail to seed the next one."""
        if not current:
            return []
        text = " ".join(current)
        chunks.append(text)
        if overlap <= 0:
            return []
        tail_words = text.split()[-overlap:]
        return [" ".join(tail_words)] if tail_words else []

    for sentence in sentences:
        words = sentence.split()
        if len(words) > chunk_size:  # hard-split an over-long sentence
            flush()
            current, current_words = [], 0
            step = max(1, chunk_size - overlap)
            for i in range(0, len(words), step):
                piece = " ".join(words[i : i + chunk_size])
                if piece:
                    chunks.append(piece)
                if i + chunk_size >= len(words):
                    break
            continue
        if current and current_words + len(words) > chunk_size:
            seed = flush()
            current = seed
            current_words = len(seed[0].split()) if seed else 0
        current.append(sentence)
        current_words += len(words)
    flush()
    return chunks


def chunk_document(
    title: str,
    content: str,
    source: str = "api",
    chunk_size: int = 180,
    overlap: int = 40,
    doc_id: str | None = None,
    metadata: dict | None = None,
) -> list[Chunk]:
    if not 1 <= chunk_size <= 2000:
        raise ValueError("chunk_size must be between 1 and 2000")
    content = _CONTROL_RE.sub("", content or "")
    title = _CONTROL_RE.sub("", title or "").strip()[:200] or "Untitled"
    source = _CONTROL_RE.sub("", source or "api").strip()[:200] or "api"
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    doc_id = doc_id or make_doc_id(title, content)
    chunks: list[Chunk] = []
    search_from = 0
    for section, body, _offset in split_sections(content):
        for piece in _pack(split_sentences(body), chunk_size, overlap):
            start = content.find(piece[:60], search_from)
            if start < 0:
                start = search_from
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{idx}",
                    doc_id=doc_id,
                    title=title,
                    source=source,
                    section=section,
                    chunk_index=idx,
                    text=piece,
                    char_start=start,
                    char_end=min(len(content), start + len(piece)),
                    word_count=len(piece.split()),
                    metadata=dict(metadata or {}),
                )
            )
            search_from = max(search_from, start)
    return chunks
