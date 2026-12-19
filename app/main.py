"""FastAPI app: Hybrid RAG Pipeline with Hybrid Search.

Run:  uvicorn app.main:app --reload --port 8000
Then: http://localhost:8000/          (frontend)
      http://localhost:8000/docs      (OpenAPI)

Security posture (see README "Security / threat model"):
- Request bodies are capped while streaming (413), uploads are read in
  bounded chunks, validated by extension + magic bytes, and PDF page/text
  counts are capped — a hostile file cannot exhaust memory.
- Per-IP rate limits on ingest/query/evaluate; optional INGEST_API_KEY
  gates every mutating/compute-heavy endpoint when set.
- Security headers + CSP on every response; CORS is off unless
  CORS_ORIGINS names explicit origins (never "*").
- Validation errors never echo submitted input back; unexpected errors
  return a generic 500 with no internals.
"""
from __future__ import annotations

import hmac
import io
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import (Depends, FastAPI, File, Header, HTTPException, Query,
                     Request, UploadFile)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .store import MAX_DOC_CHARS, DocumentStore, default_sample_dir, load_qa

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = ROOT / "frontend" / "dist"
FRONTEND = FRONTEND_DIST / "index.html"

MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", str(2 * 1024 * 1024)))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
MAX_PDF_PAGES = int(os.environ.get("MAX_PDF_PAGES", "100"))


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(os.environ.get(name, default))))
    except ValueError:
        return default


store = DocumentStore(
    chunk_size=_env_int("CHUNK_SIZE", 180, 20, 2000),
    overlap=_env_int("CHUNK_OVERLAP", 40, 0, 1999),
)
if store.overlap >= store.chunk_size:  # bad env combo must not crash boot
    store.overlap = store.chunk_size // 4
if os.environ.get("SEED_SAMPLE_CORPUS", "1") == "1":
    sample_dir = default_sample_dir()
    if sample_dir.exists():
        store.seed_sample_corpus(sample_dir)

app = FastAPI(
    title="Hybrid RAG Pipeline",
    description="Dense + BM25 hybrid retrieval, RRF fusion, reranking, "
                "grounded cited answers with citation verification.",
    version="1.1.0",
)

# ------------------------------------------------------------------ CORS ---
_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",")
            if o.strip() and o.strip() != "*"]
if _origins:  # same-origin by default; explicit allowlist only
    app.add_middleware(CORSMiddleware, allow_origins=_origins,
                       allow_methods=["GET", "POST"], allow_headers=["*"],
                       allow_credentials=False)

# ------------------------------------------------------- body size cap ---
class BodySizeLimitMiddleware:
    """Pure-ASGI cap: buffer the body up to the limit, discard the rest.

    Buffering is bounded by ``max_bytes``; anything beyond is drained and
    dropped (draining matters — replying while the client is still sending
    resets the connection). The streaming count is authoritative, so
    chunked / lying Content-Length clients are covered too. A hard drain
    ceiling stops an endless body from pinning the connection forever.
    """

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes
        self.drain_ceiling = max_bytes * 32

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") in {"GET", "HEAD"}:
            await self.app(scope, receive, send)
            return
        body, seen = b"", 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            seen += len(chunk)
            if seen <= self.max_bytes:
                body += chunk
            if seen > self.drain_ceiling:
                break
            if not message.get("more_body"):
                break
        if seen > self.max_bytes:
            payload = b'{"detail":"request body too large"}'
            await send({"type": "http.response.start", "status": 413,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length",
                                     str(len(payload)).encode()),
                                    (b"x-content-type-options", b"nosniff"),
                                    (b"x-frame-options", b"DENY")]})
            await send({"type": "http.response.body", "body": payload})
            return
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body,
                        "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


# ----------------------------------------------------- security headers ---
# script-src is same-origin only: the Vite build emits external JS, so no
# inline script is needed (style keeps 'unsafe-inline' for Radix inline
# styles / the dark-background paint in index.html).
_CSP = ("default-src 'self'; script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", _CSP)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy",
                                "camera=(), microphone=(), geolocation=()")
    if request.url.scheme == "https":
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


# ------------------------------------------------------------ rate limit ---
_RATE_LIMITS = {"/ingest": 30, "/ingest/file": 20, "/query": 120,
                "/evaluate": 30}  # per IP per minute
_hits: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    limit = _RATE_LIMITS.get(request.url.path)
    if limit and request.method == "POST":
        key = f"{request.client.host if request.client else '?'}:{request.url.path}"
        now = time.monotonic()
        bucket = _hits[key]
        while bucket and bucket[0] < now - 60:
            bucket.popleft()
        if len(bucket) >= limit:
            return JSONResponse({"detail": "rate limit exceeded"},
                                status_code=429,
                                headers={"Retry-After": "60"})
        bucket.append(now)
        if len(_hits) > 10000:  # bound limiter memory itself
            _hits.clear()
    return await call_next(request)


app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)

# --------------------------------------------------------- error hygiene ---
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    # Strip `input`/`ctx`: never echo submitted content (could be huge or
    # sensitive) back to the caller.
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]}
              for e in exc.errors()]
    return JSONResponse({"detail": errors}, status_code=422)


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    return JSONResponse({"detail": "internal error"}, status_code=500)


# ------------------------------------------------------------ API key ---
def require_ingest_key(x_api_key: str | None = Header(default=None)) -> None:
    """Mutating endpoints are open for the local demo, but setting
    INGEST_API_KEY turns them into authenticated endpoints (constant-time
    comparison). Set it before exposing the service beyond localhost."""
    expected = os.environ.get("INGEST_API_KEY")
    if expected and not (x_api_key and hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "missing or invalid API key")


# ---------------------------------------------------------------- models ---
class IngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=MAX_DOC_CHARS)
    source: str = Field("api", max_length=200)
    metadata: dict = Field(default_factory=dict)

    @field_validator("title", "content")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(4, ge=1, le=20)
    mode: str = Field("extractive", pattern="^(extractive|llm)$")

    @field_validator("question")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()


class QaItem(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    expected_title: str = Field("", max_length=200)


class EvaluateRequest(BaseModel):
    qa_items: list[QaItem] | None = Field(default=None, max_length=100)
    top_k: int = Field(4, ge=1, le=20)


# ---------------------------------------------------------------- routes ---
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": len(store.documents),
            "chunks": len(store.chunks)}


@app.get("/", include_in_schema=False)
def index():
    if FRONTEND.exists():
        return FileResponse(FRONTEND, media_type="text/html",
                            headers={"Cache-Control": "no-cache"})
    return JSONResponse({"service": "hybrid-rag-pipeline", "docs": "/docs",
                         "frontend": "build it: cd frontend && npm ci && npm run build"})


# Hashed Vite assets, same-origin only (CSP script-src/style-src 'self').
if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"),
              name="frontend-assets")


@app.post("/ingest", status_code=201, dependencies=[Depends(require_ingest_key)])
def ingest(req: IngestRequest) -> dict:
    try:
        return store.ingest(req.title, req.content, source=req.source,
                            metadata=req.metadata)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


async def _read_bounded(file: UploadFile, limit: int) -> bytes:
    chunks, total = [], 0
    while True:
        block = await file.read(64 * 1024)
        if not block:
            break
        total += len(block)
        if total > limit:
            raise HTTPException(413, "uploaded file too large")
        chunks.append(block)
    return b"".join(chunks)


@app.post("/ingest/file", status_code=201,
          dependencies=[Depends(require_ingest_key)])
async def ingest_file(file: UploadFile = File(...)) -> dict:
    """Ingest .txt/.md, or .pdf text via pypdf. Extension, magic bytes,
    size, page count and extracted-text size are all validated; the
    client filename is never used as a filesystem path."""
    raw_name = file.filename or "upload"
    # Basename only, no traversal/control chars survive into title/source.
    name = _SAFE_NAME_RE.sub("_", Path(raw_name.replace("\\", "/")).name)[:120]
    suffix = Path(name).suffix.lower()
    if suffix not in {".txt", ".md", ".markdown", ".pdf"}:
        raise HTTPException(415, "unsupported file type (use .txt, .md or .pdf)")
    raw = await _read_bounded(file, MAX_UPLOAD_BYTES)
    if not raw:
        raise HTTPException(422, "uploaded file is empty")

    if suffix == ".pdf":
        if not raw.startswith(b"%PDF-"):  # extension spoofing
            raise HTTPException(415, "file is not a PDF")
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise HTTPException(501, "pypdf not installed") from exc
        try:
            reader = PdfReader(io.BytesIO(raw))
            if reader.is_encrypted:
                raise HTTPException(422, "encrypted PDFs are not supported")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise HTTPException(413, f"PDF exceeds {MAX_PDF_PAGES} pages")
            parts, total_chars = [], 0
            for page in reader.pages:
                text = page.extract_text() or ""
                total_chars += len(text)
                if total_chars > MAX_DOC_CHARS:  # decompression-bomb guard
                    raise HTTPException(413, "extracted PDF text too large")
                parts.append(text)
            content = "\n\n".join(parts)
        except HTTPException:
            raise
        except Exception as exc:  # corrupt/hostile PDF: generic, no internals
            raise HTTPException(422, "could not parse PDF") from exc
        if not content.strip():
            raise HTTPException(422, "no extractable text in PDF (scanned?)")
    else:
        if b"\x00" in raw[:8192]:  # binary masquerading as text
            raise HTTPException(415, "file does not look like text")
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(415, "text file must be UTF-8") from exc

    title = Path(name).stem.replace("-", " ").replace("_", " ").strip().title()
    try:
        return store.ingest(title or "Upload", content,
                            source=f"upload/{name}")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/documents")
def documents() -> dict:
    docs = store.list_documents()
    return {"count": len(docs), "documents": docs}


@app.post("/query")
def query(req: QueryRequest) -> dict:
    try:
        return store.query(req.question, top_k=req.top_k, mode=req.mode)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/evaluate")
def evaluate_sample(top_k: int = Query(4, ge=1, le=20)) -> dict:
    qa_path = default_sample_dir() / "qa_eval.json"
    if not qa_path.exists():
        raise HTTPException(404, "sample QA set not found")
    return store.evaluate(load_qa(qa_path), top_k=top_k)


@app.post("/evaluate", dependencies=[Depends(require_ingest_key)])
def evaluate_custom(req: EvaluateRequest) -> dict:
    if req.qa_items is None:
        qa_path = default_sample_dir() / "qa_eval.json"
        if not qa_path.exists():
            raise HTTPException(404, "sample QA set not found")
        items = load_qa(qa_path)
    else:
        items = [item.model_dump() for item in req.qa_items]
    try:
        return store.evaluate(items, top_k=req.top_k)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
