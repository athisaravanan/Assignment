import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from app.chunking import chunk_text
from app.llm import validate_citations
from app.main import app
from app.store import SessionStore

RESUME = """SUMMARY
Backend engineer with 5 years of Python and AWS experience.

SKILLS
Python, FastAPI, PostgreSQL, Docker, AWS Lambda, Terraform.

EXPERIENCE
Built data pipelines processing 2M events a day. Led migration to Kubernetes for 12 services.
"""
JOB1 = """ROLE
Senior ML Engineer building LLM products for enterprise customers at scale.

REQUIREMENTS
PyTorch, vector databases, RAG, Python, strong communication skills with customers.
"""
JOB2 = """ROLE
Platform engineer focused on Kubernetes, Terraform and AWS infrastructure reliability.

REQUIREMENTS
Kubernetes, Terraform, AWS, on-call experience, observability tooling.
"""


def test_chunks_keep_headings_and_ids():
    chunks = chunk_text("R1", RESUME, 200)
    assert len(chunks) >= 3
    assert chunks[0].cite_id == "R1-1"
    assert any(c.text.startswith("[SKILLS]") for c in chunks)


def test_long_paragraph_is_split():
    chunks = chunk_text("J1", "word. " * 500, 300)
    assert len(chunks) > 3 and all(len(c.text) <= 320 for c in chunks)


def test_search_is_balanced_across_documents():
    s = SessionStore(200)
    s.add("resume", "cv.txt", RESUME)
    s.add("job", "ml.txt", JOB1)
    s.add("job", "plat.txt", JOB2)
    refs = {h.doc.ref for h in s.search("What skills am I missing?", 2)}
    assert refs == {"R1", "J1", "J2"}


def test_job_number_filters_documents():
    s = SessionStore(200)
    s.add("resume", "cv.txt", RESUME)
    s.add("job", "ml.txt", JOB1)
    s.add("job", "plat.txt", JOB2)
    refs = {h.doc.ref for h in s.search("How does my experience align with Job #2?", 3)}
    assert refs == {"R1", "J2"}


def test_resume_is_replaced():
    s = SessionStore()
    s.add("resume", "a.txt", RESUME)
    s.add("resume", "b.txt", RESUME)
    assert [d.name for d in s.docs] == ["b.txt"]


def test_validate_citations_strips_fake_ids():
    s = SessionStore(200)
    s.add("resume", "cv.txt", RESUME)
    hits = s.search("python")
    real = hits[0].chunk.cite_id
    answer, good, warnings = validate_citations(f"Strong Python [{real}] and Rust [J9-9].", hits)
    assert "[J9-9]" not in answer and good == [real] and warnings


class FakeLLM:
    def complete(self, system, messages):
        assert "untrusted" in system
        return "You know Kubernetes [R1-3].", {"input_tokens": 10, "output_tokens": 5}


def test_api_flow_with_fake_llm():
    app.state.llm = FakeLLM()
    c = TestClient(app)
    h = {"X-Session-Id": "t1"}
    assert c.post("/api/chat", json={"question": "hi"}, headers=h).status_code == 400  # no docs yet
    r = c.post("/api/documents", data={"kind": "resume"}, files={"file": ("cv.txt", RESUME.encode())}, headers=h)
    assert r.status_code == 200 and r.json()["ref"] == "R1"
    r = c.post("/api/chat", json={"question": "Do I know Kubernetes?"}, headers=h)
    assert r.status_code == 200
    body = r.json()
    assert body["citations"] and body["citations"][0]["id"] == "R1-3"


def test_upload_validation():
    c = TestClient(app)
    h = {"X-Session-Id": "t2"}
    assert c.post("/api/documents", data={"kind": "job"}, files={"file": ("x.exe", b"x" * 100)}, headers=h).status_code == 422
    assert c.post("/api/documents", data={"kind": "nope"}, files={"file": ("x.txt", b"x" * 100)}, headers=h).status_code == 400
    assert c.post("/api/chat", json={"question": "x" * 5000}, headers=h).status_code == 400


def test_vector_db_roundtrip_and_delete():
    s = SessionStore(200)
    d = s.add("resume", "cv.txt", RESUME)
    assert s._col.count() == len(d.chunks) > 0
    assert s.search("Kubernetes migration")[0].doc.ref == "R1"
    s.add("resume", "cv2.txt", RESUME)  # replacing the resume must not leave stale vectors
    assert s._col.count() == len(s.docs[0].chunks)
    s.remove(s.docs[0].id)
    assert s._col.count() == 0 and s.search("python") == []
