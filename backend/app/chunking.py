"""Section-aware chunking.

Resumes and job posts are short and structured, so we split on blank lines,
remember the latest heading, and pack paragraphs up to ~max_chars. The heading
is prepended to every chunk so "Requirements" or "Experience" survives retrieval.
"""
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    doc_ref: str  
    index: int
    text: str

    @property
    def cite_id(self) -> str:
        return f"{self.doc_ref}-{self.index}"


def _is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 60 or line.endswith((".", ",", ";")):
        return False
    return line.isupper() or line.endswith(":") or line.startswith("#")


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_text(doc_ref: str, text: str, max_chars: int = 900) -> list[Chunk]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    pieces: list[tuple[str, str]] = []  
    heading = ""
    for block in blocks:
        first, _, rest = block.partition("\n")
        if _is_heading(first):
            heading = first.strip(" #:")
            block = rest.strip()
            if not block:
                continue
        for part in _split_long(block, max_chars):
            pieces.append((heading, part))

    chunks: list[Chunk] = []
    buf_heading, buf = "", ""
    for heading, part in pieces:
        if buf and (heading != buf_heading or len(buf) + len(part) > max_chars):
            chunks.append(_make(doc_ref, len(chunks) + 1, buf_heading, buf))
            buf = ""
        buf_heading = heading
        buf = f"{buf}\n{part}".strip()
    if buf:
        chunks.append(_make(doc_ref, len(chunks) + 1, buf_heading, buf))
    return chunks


def _make(doc_ref: str, index: int, heading: str, body: str) -> Chunk:
    text = f"[{heading}] {body}" if heading else body
    return Chunk(doc_ref=doc_ref, index=index, text=text)
