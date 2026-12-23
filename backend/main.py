import asyncio
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .documents import MAX_BYTES, TESS, page_png
from .evaluate import evaluate, seed
from .search import Model, generated, local_answer, ranking, rewrite
from .store import Store

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA = Path(os.getenv("SIFT_DATA", ROOT / "data"))
CACHE = Path(os.getenv("SIFT_MODELS", DATA / "models"))
MODE = os.getenv("SIFT_ENCODER", "neural")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


@asynccontextmanager
async def lifespan(app):
    model = Model(MODE, CACHE)
    app.state.store = Store(DATA / MODE, model)
    try:
        yield
    finally:
        app.state.store.close()


app = FastAPI(title="Sift", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "testserver", "[::1]"],
)


@app.middleware("http")
async def scope(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and urlparse(origin).netloc != request.headers.get("host"):
        return JSONResponse(
            {"detail": "Use the same address for the app and API."}, 403
        )
    length = request.headers.get("content-length")
    if length and (not length.isdecimal() or int(length) > MAX_BYTES + 65536):
        return JSONResponse({"detail": "Maximum file size is 15 MB."}, 413)
    cookie = request.cookies.get("sift_space", "")
    owner = cookie if re.fullmatch("[0-9a-f]{32}", cookie) else uuid.uuid4().hex
    request.state.owner = owner
    res = await call_next(request)
    if owner != cookie:
        res.set_cookie(
            "sift_space",
            owner,
            max_age=31536000,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
        )
    res.headers["X-Content-Type-Options"] = "nosniff"
    res.headers["Referrer-Policy"] = "no-referrer"
    res.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"
    )
    if request.url.path.startswith("/api/"):
        res.headers["Cache-Control"] = "no-store"
    return res


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"detail": str(exc)[:240]}, 422)


@app.exception_handler(KeyError)
async def missing(request, exc):
    return JSONResponse({"detail": "This source is no longer available."}, 404)


@app.get("/api/info")
def info(req: Request):
    return {
        "mode": MODE,
        "reader": "qa" if app.state.store.model.reader else "sentences",
        "gemini": bool(os.getenv("GEMINI_API_KEY")),
        "ocr": bool(TESS),
        "judge": bool(find_spec("ragas") and os.getenv("GEMINI_API_KEY")),
        "documents": app.state.store.documents(req.state.owner),
    }


@app.post("/api/sample")
def example(req: Request):
    ids = seed(app.state.store, req.state.owner)
    return {**info(req), "sample_ids": ids}


@app.post("/api/documents")
def upload(req: Request, file: UploadFile = File(...)):
    name = (file.filename or "untitled").replace("\\", "/").split("/")[-1][:190]
    raw = file.file.read(MAX_BYTES + 1)
    try:
        key = app.state.store.add(req.state.owner, name, raw)
    except ValueError:
        raise
    except Exception as err:
        raise HTTPException(
            422,
            "Could not process this file. Check the format and embedding configuration.",
        ) from err
    return {**info(req), "id": key}


@app.delete("/api/documents/{doc}")
def remove(req: Request, doc: str):
    app.state.store.delete(req.state.owner, doc)
    return info(req)


@app.get("/api/documents/{doc}/{page}")
def evidence(req: Request, doc: str, page: int):
    name, _, row, count = app.state.store.page(req.state.owner, doc, page)
    return {
        **row,
        "count": count,
        "name": name,
        "preview": Path(name).suffix.lower() in (".pdf", ".jpg", ".png", ".jpeg"),
    }


class Highlight(BaseModel):
    quote: str = Field("", max_length=3000)


@app.post("/api/documents/{doc}/{page}/preview")
def preview(req: Request, doc: str, page: int, h: Highlight):
    name, raw, row, _ = app.state.store.page(req.state.owner, doc, page)
    ext = Path(name).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".pdf"):
        raise HTTPException(404, "Text preview only.")
    return Response(page_png(raw, ext, page, h.quote), media_type="image/png")


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=1400)
    ids: list[str] | None = Field(default=None, max_length=150)
    history: list[str] = Field(default_factory=list, max_length=6)
    method: str = Field(default="rerank", pattern=r"^(bm25|vector|hybrid|rerank)$")
    gemini: bool = False


@app.post("/api/chat")
def ask(req: Request, body: Ask):
    started = time.perf_counter()
    if not body.question.strip():
        raise ValueError("Enter a question.")
    store = app.state.store
    rows, filt = store.scope(req.state.owner, body.ids)
    q = rewrite(body.question, [p[:450] for p in body.history])
    sem = {} if body.method == "bm25" else store.similarities(q, filt)
    hits = ranking(q, rows, sem, store.model, body.method == "rerank")[body.method]
    if body.gemini and hits:
        try:
            claims = generated(q, hits)
        except Exception as exc:
            raise HTTPException(
                502,
                "Gemini could not respond. Check the API key, quota and model, or switch to Local.",
            ) from exc
    else:
        claims = local_answer(q, hits, reader=store.model.reader)
    if not claims:
        message = "I couldn’t find enough evidence in the selected documents. Try a different question or select more files."
    else:
        message = "\n".join(x["text"] for x in claims)
    return {
        "answer": message,
        "claims": claims,
        "query": q,
        "abstained": not claims,
        "trace": [
            {k: d[k] for k in ("name", "page", "label", "cosine", "bm25", "rerank")}
            for d in hits
        ],
        "method": body.method,
        "elapsed": round((time.perf_counter() - started) * 1000),
        "gemini": body.gemini,
    }


@app.post("/api/benchmark")
def benchmark():
    return evaluate(app.state.store)


@app.post("/api/judge")
def judge():
    if not find_spec("ragas") or not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            400, "Install requirements-eval.txt and configure Gemini first."
        )
    try:
        from .judge import audit

        return asyncio.run(audit(evaluate(app.state.store), app.state.store.model))
    except Exception as exc:
        raise HTTPException(
            502,
            "RAGAS could not score these samples. Check SDK, quota, key and model settings.",
        ) from exc


if (ROOT / "web").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="frontend")
