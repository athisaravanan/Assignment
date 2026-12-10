import json
import logging
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import settings
from .llm import SYSTEM_PROMPT, AnthropicLLM, GeminiError, GeminiLLM, build_messages, validate_citations
from .parsing import ParseError, extract_text
from .store import Sessions

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("career-intel")


def jlog(event: str, **fields) -> None:
    log.info(json.dumps({"event": event, **fields}))


app = FastAPI(title="Career Intelligence Assistant")
app.state.sessions = Sessions(settings.chunk_chars)
app.state.llm = None  
app.state.metrics = {"requests": 0, "chats": 0, "errors": 0, "input_tokens": 0, "output_tokens": 0}


def get_llm():
    if app.state.llm is None:
        if settings.gemini_api_key:
            app.state.llm = GeminiLLM(settings.gemini_api_key, settings.gemini_model, settings.max_tokens)
        elif settings.api_key:
            app.state.llm = AnthropicLLM(settings.api_key, settings.model, settings.max_tokens)
        else:
            raise HTTPException(503, "Set GEMINI_API_KEY or ANTHROPIC_API_KEY on the server.")
    return app.state.llm


@app.middleware("http")
async def observe(request: Request, call_next):
    rid = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    app.state.metrics["requests"] += 1
    try:
        response = await call_next(request)
    except Exception:
        app.state.metrics["errors"] += 1
        jlog("unhandled_error", request_id=rid, path=request.url.path)
        raise
    ms = round((time.perf_counter() - start) * 1000)
    response.headers["X-Request-Id"] = rid
    if request.url.path.startswith("/api"):
        jlog("request", request_id=rid, method=request.method, path=request.url.path, status=response.status_code, ms=ms)
    return response


def session_store(session_id: str):
    if not session_id or len(session_id) > 64:
        raise HTTPException(400, "Missing X-Session-Id header.")
    return app.state.sessions.get(session_id)


def doc_json(d):
    return {"id": d.id, "ref": d.ref, "kind": d.kind, "name": d.name, "chunks": len(d.chunks), "chars": len(d.text)}


@app.get("/health")
def health():
    from .embeddings import get_embedder

    emb = get_embedder(settings.embedding_backend, settings.embedding_model).name
    return {"status": "ok", "model": settings.model, "llm_configured": bool(settings.api_key or settings.gemini_api_key),
            "embedder": emb, "vector_db": "chromadb"}


@app.get("/api/metrics")
def metrics():
    return app.state.metrics


@app.get("/api/documents")
def list_documents(x_session_id: str = Header("")):
    return [doc_json(d) for d in session_store(x_session_id).docs]


@app.post("/api/documents")
async def upload(
    kind: str = Form(...), file: UploadFile = File(...), x_session_id: str = Header("")
):
    store = session_store(x_session_id)
    if kind not in ("resume", "job"):
        raise HTTPException(400, "kind must be 'resume' or 'job'.")
    if kind == "job" and sum(d.kind == "job" for d in store.docs) >= settings.max_docs:
        raise HTTPException(400, f"You can add up to {settings.max_docs} job postings.")
    data = await file.read()
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"File is larger than {settings.max_upload_bytes // (1024 * 1024)} MB.")
    try:
        text = extract_text(file.filename or "upload.txt", data)
    except ParseError as e:
        raise HTTPException(422, str(e))
    doc = store.add(kind, file.filename or "upload", text)
    jlog("ingest", ref=doc.ref, kind=kind, chars=len(text), chunks=len(doc.chunks))
    return doc_json(doc)


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, x_session_id: str = Header("")):
    if not session_store(x_session_id).remove(doc_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": doc_id}


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    history: list[dict] = []


@app.post("/api/chat")
def chat(req: ChatRequest, x_session_id: str = Header("")):
    store = session_store(x_session_id)
    question = req.question.strip()
    if len(question) > settings.max_question_chars:
        raise HTTPException(400, f"Questions are limited to {settings.max_question_chars} characters.")
    if not store.docs:
        raise HTTPException(400, "Upload a resume and at least one job posting first.")

    t0 = time.perf_counter()
    hits = store.search(question, settings.top_k_per_doc)
    t_retrieve = time.perf_counter()
    msgs = build_messages(question, req.history, hits, settings.history_turns)
    try:
        raw, usage = get_llm().complete(SYSTEM_PROMPT, msgs)
    except HTTPException:
        raise
    except Exception as e: 
        app.state.metrics["errors"] += 1
        jlog("llm_error", error=type(e).__name__, detail=str(e)[:300])
        msg = str(e).lower()
        if "credit balance" in msg:
            raise HTTPException(502, "The Anthropic account is out of credits. Add credits under Plans & Billing, then retry.")
        if getattr(e, "status_code", None) in (401, 403):
            raise HTTPException(502, "The Anthropic API key was rejected. Check ANTHROPIC_API_KEY.")
        if isinstance(e, GeminiError):
            raise HTTPException(502, f"Gemini rejected the request ({e.status_code}): {e.detail[:200]}")
        raise HTTPException(502, "The language model request failed. Try again in a moment.")
    answer, cited, warnings = validate_citations(raw, hits)

    m = app.state.metrics
    m["chats"] += 1
    m["input_tokens"] += usage.get("input_tokens", 0)
    m["output_tokens"] += usage.get("output_tokens", 0)
    total_ms = round((time.perf_counter() - t0) * 1000)
    jlog("chat", retrieved=[h.chunk.cite_id for h in hits], cited=cited, warnings=len(warnings),
         retrieve_ms=round((t_retrieve - t0) * 1000), total_ms=total_ms, **usage)

    by_id = {h.chunk.cite_id: h for h in hits}
    return {
        "answer": answer,
        "citations": [
            {"id": c, "doc": by_id[c].doc.name, "ref": by_id[c].doc.ref, "text": by_id[c].chunk.text} for c in cited
        ],
        "warnings": warnings,
        "usage": usage,
        "latency_ms": total_ms,
    }


FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
if not FRONTEND.exists(): 
    FRONTEND = Path("/app/frontend")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")
