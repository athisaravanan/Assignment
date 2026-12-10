"""Per-session document store with hybrid retrieval.

Chunks are embedded (see embeddings.py) and kept in a ChromaDB collection
(in-memory, one collection per session). Search blends semantic similarity from
the vector DB with TF-IDF keyword overlap, so "container orchestration" finds
a "Kubernetes" chunk while exact skills ("PyTorch", "C++") still rank high.
"""
import re
import threading
import uuid
from dataclasses import dataclass, field

import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .chunking import Chunk, chunk_text
from .config import settings
from .embeddings import Embedder, get_embedder

_chroma = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False, allow_reset=True))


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
    def __init__(self, chunk_chars: int = 900, embedder: Embedder | None = None, semantic_weight: float | None = None):
        self.docs: list[Document] = []
        self.chunk_chars = chunk_chars
        self.embedder = embedder or get_embedder(settings.embedding_backend, settings.embedding_model)
        self.semantic_weight = settings.semantic_weight if semantic_weight is None else semantic_weight
        self._lock = threading.Lock()
        self._col = _chroma.create_collection(
            f"s_{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"}
        )
        self._vec: TfidfVectorizer | None = None
        self._matrix = None
        self._all: list[Chunk] = []

    def add(self, kind: str, name: str, text: str) -> Document:
        with self._lock:
            if kind == "resume":  
                for old in [d for d in self.docs if d.kind == "resume"]:
                    self._delete_vectors(old.id)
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
            self._index_vectors(doc)
            self._reindex()
            return doc

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            before = len(self.docs)
            self._delete_vectors(doc_id)
            self.docs = [d for d in self.docs if d.id != doc_id]
            self._reindex()
            return len(self.docs) < before

    def _index_vectors(self, doc: Document) -> None:
        if not doc.chunks:
            return
        self._col.upsert(
            ids=[f"{doc.id}:{c.index}" for c in doc.chunks],
            embeddings=self.embedder.embed_documents([c.text for c in doc.chunks]),
            documents=[c.text for c in doc.chunks],
            metadatas=[{"doc_id": doc.id, "index": c.index} for c in doc.chunks],
        )

    def _delete_vectors(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def close(self) -> None:
        try:
            _chroma.delete_collection(self._col.name)
        except Exception:
            pass

    def _semantic_scores(self, query: str, doc: Document) -> dict[int, float]:
        """Cosine similarity (0..1) of the query to each chunk of `doc`, from the vector DB."""
        if not doc.chunks:
            return {}
        r = self._col.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=len(doc.chunks),
            where={"doc_id": doc.id},
        )
        return {m["index"]: max(0.0, 1.0 - d) for m, d in zip(r["metadatas"][0], r["distances"][0])}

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
        kw = linear_kernel(self._vec.transform([query]), self._matrix)[0]
        kw_by_chunk = {id(c): s for c, s in zip(self._all, kw)}
        w = self.semantic_weight

        hits: list[Hit] = []
        for doc in self.docs:
            if wanted and doc.kind == "job" and doc.ref not in wanted:
                continue
            sem = self._semantic_scores(query, doc)
            score = {id(c): w * sem.get(c.index, 0.0) + (1 - w) * float(kw_by_chunk[id(c)]) for c in doc.chunks}
            ranked = sorted(doc.chunks, key=lambda c: score[id(c)], reverse=True)
            for c in ranked[:k_per_doc]:
                hits.append(Hit(c, doc, score[id(c)]))
        return hits


class Sessions:
    def __init__(self, chunk_chars: int = 900):
        self._s: dict[str, SessionStore] = {}
        self._chunk = chunk_chars

    def get(self, session_id: str) -> SessionStore:
        if session_id not in self._s:
            self._s[session_id] = SessionStore(self._chunk)
        return self._s[session_id]
