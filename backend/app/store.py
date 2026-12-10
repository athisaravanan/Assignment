"""In-memory, per-session document store with TF-IDF retrieval.

Why TF-IDF and not embeddings: the corpus is one resume + a handful of job posts
(tens of chunks). Keyword overlap on skills ("Kubernetes", "PyTorch") is exactly
the signal we want, there are no extra API keys or model downloads, and
`Retriever` is the seam to swap in embeddings + a vector DB later.
"""
import re
import threading
import uuid
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .chunking import Chunk, chunk_text


@dataclass
class Document:
    id: str
    ref: str  
    kind: str 
    name: str
    text: str
    chunks: list[Chunk] = field(default_factory=list)


@dataclass
class Hit:
    chunk: Chunk
    doc: Document
    score: float


class SessionStore:
    def __init__(self, chunk_chars: int = 900):
        self.docs: list[Document] = []
        self.chunk_chars = chunk_chars
        self._lock = threading.Lock()
        self._vec: TfidfVectorizer | None = None
        self._matrix = None
        self._all: list[Chunk] = []

    def add(self, kind: str, name: str, text: str) -> Document:
        with self._lock:
            if kind == "resume":  
                self.docs = [d for d in self.docs if d.kind != "resume"]
                ref = "R1"
            else:
                used = {d.ref for d in self.docs}
                n = 1
                while f"J{n}" in used:
                    n += 1
                ref = f"J{n}"
            doc = Document(uuid.uuid4().hex[:8], ref, kind, name, text)
            doc.chunks = chunk_text(ref, text, self.chunk_chars)
            self.docs.append(doc)
            self._reindex()
            return doc

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            before = len(self.docs)
            self.docs = [d for d in self.docs if d.id != doc_id]
            self._reindex()
            return len(self.docs) < before

    def _reindex(self) -> None:
        self._all = [c for d in self.docs for c in d.chunks]
        if not self._all:
            self._vec, self._matrix = None, None
            return
        self._vec = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b[\w+#.]{2,}\b"
        )
        self._matrix = self._vec.fit_transform([c.text for c in self._all])

    def search(self, query: str, k_per_doc: int = 4) -> list[Hit]:
        """Top-k chunks *per document*, so a question about several jobs
        never gets crowded out by one long posting. If the question names a
        job ("Job #2"), only that job (plus the resume) is searched."""
        if not self._all or self._vec is None:
            return []
        wanted = {f"J{n}" for n in re.findall(r"(?:job|role|posting|position)\s*#?\s*(\d+)", query, re.I)}
        scores = linear_kernel(self._vec.transform([query]), self._matrix)[0]
        by_chunk = {id(c): s for c, s in zip(self._all, scores)}

        hits: list[Hit] = []
        for doc in self.docs:
            if wanted and doc.kind == "job" and doc.ref not in wanted:
                continue
            ranked = sorted(doc.chunks, key=lambda c: by_chunk[id(c)], reverse=True)
            if by_chunk[id(ranked[0])] == 0:
                ranked = doc.chunks
            for c in ranked[:k_per_doc]:
                hits.append(Hit(c, doc, float(by_chunk[id(c)])))
        return hits


class Sessions:
    def __init__(self, chunk_chars: int = 900):
        self._s: dict[str, SessionStore] = {}
        self._chunk = chunk_chars

    def get(self, session_id: str) -> SessionStore:
        return self._s.setdefault(session_id, SessionStore(self._chunk))
