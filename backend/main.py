import asyncio
import json
import logging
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
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .documents import MAX_BYTES, TESS, page_png
from .evaluate import evaluate, seed
from .search import (
    CODE,
    Model,
    SearchScope,
    generated,
    identifiers,
    local_answer,
    rewrite,
)
from .reasoning import DUE, MONEY, compare, validate, calculator, common_languages
from .bridge import bridge
from .languages import expand
from .workspace import Workspace, LIFE
from .store import Store

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA = Path(os.getenv("SIFT_DATA", ROOT / "data"))
CACHE = Path(os.getenv("SIFT_MODELS", DATA / "models"))
MODE = os.getenv("SIFT_ENCODER", "neural")
PUBLIC = os.getenv("SIFT_DEMO") == "1"
SECURE = os.getenv("SIFT_HTTPS") == "1"
HOSTS = ["localhost", "127.0.0.1", "testserver", "[::1]"] + [
    s.strip() for s in os.getenv("SIFT_HOSTS", "").split(",") if s.strip()
]
if os.getenv("RENDER_EXTERNAL_HOSTNAME"):
    HOSTS.append(os.environ["RENDER_EXTERNAL_HOSTNAME"])
LOG = logging.getLogger("uvicorn.error")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


@asynccontextmanager
async def lifespan(app):
    if PUBLIC and MODE == "gemini":
        raise RuntimeError("Sample hosting requires a local encoder")
    model = Model(MODE, CACHE)
    app.state.store = Store(DATA / MODE, model)
    app.state.accounts = Workspace(DATA / MODE)
    if PUBLIC:
        seed(app.state.store, "public-samples")
    try:
        yield
    finally:
        app.state.accounts.close()
        app.state.store.close()


app = FastAPI(title="Sift", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=HOSTS,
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
    state = app.state.accounts
    user = (
        await run_in_threadpool(state.identify, request.cookies.get("sift_token"))
        if not PUBLIC
        else None
    )
    request.state.username = user[1] if user else None
    request.state.owner = "public-samples" if PUBLIC else user[0] if user else owner
    request.state.history_owner = user[0] if user else owner
    path = request.url.path
    if request.method in {"POST", "DELETE"}:
        if PUBLIC and (
            path.startswith(("/api/documents", "/api/jobs", "/api/auth", "/api/judge"))
        ):
            return JSONResponse({"detail": "Sample site is read-only."}, 403)
        ip = request.client.host if request.client else "local"
        if path.startswith("/api/auth/") and path != "/api/auth/logout":
            allowed = await run_in_threadpool(state.limit, "login:" + ip, 20)
        else:
            allowed = await run_in_threadpool(
                state.limit,
                "api:" + request.state.history_owner,
                int(os.getenv("SIFT_RATE_LIMIT", "120")),
            )
        if not allowed:
            return JSONResponse(
                {"detail": "Too many requests. Try again in a minute."},
                429,
                headers={"Retry-After": "60"},
            )
    res = await call_next(request)
    if owner != cookie:
        res.set_cookie(
            "sift_space",
            owner,
            max_age=31536000,
            httponly=True,
            samesite="strict",
            secure=SECURE or request.url.scheme == "https",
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


class Login(BaseModel):
    username: str = Field(max_length=40)
    password: str = Field(max_length=128)


@app.get("/healthz")
def health():
    return {"status": "ok", "mode": MODE}


@app.post("/api/auth/{action}")
def authenticate(req: Request, action: str, body: Login | None = None):
    accounts = app.state.accounts
    if action == "logout":
        accounts.identify(req.cookies.get("sift_token"), revoke=True)
        res = JSONResponse({"ok": True})
        res.delete_cookie("sift_token")
        res.delete_cookie("sift_space")
        return res
    if action not in {"login", "signup"} or body is None:
        raise ValueError("Choose login or signup")
    token = accounts.login(body.username, body.password, action == "signup")
    res = JSONResponse({"ok": True})
    res.set_cookie(
        "sift_token",
        token,
        max_age=LIFE,
        secure=SECURE or req.url.scheme == "https",
        httponly=True,
        samesite="strict",
    )
    return res


@app.get("/api/threads")
def threads(req: Request):
    return [] if PUBLIC else app.state.accounts.threads(req.state.history_owner)


@app.get("/api/threads/{thread}")
def thread_detail(req: Request, thread: str):
    turns = app.state.accounts.history(req.state.history_owner, thread)
    if PUBLIC or not turns:
        raise KeyError(thread)
    return turns


@app.delete("/api/threads/{thread}")
def forget(req: Request, thread: str):
    app.state.accounts.forget(req.state.history_owner, thread)
    return {"ok": True}


@app.post("/api/jobs", status_code=202)
def queue(req: Request, file: UploadFile = File(...)):
    name = (file.filename or "untitled").replace(chr(92), "/").split("/")[-1][:190]
    raw = file.file.read(MAX_BYTES + 1)
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("Choose a file up to 15 MB")
    return {
        "job": app.state.accounts.submit(
            req.state.owner, app.state.store.add, req.state.owner, name, raw
        )
    }


@app.get("/api/jobs/{key}")
def status(req: Request, key: str):
    return app.state.accounts.status(req.state.owner, key)


@app.get("/api/info")
def info(req: Request):
    return {
        "mode": MODE,
        "username": req.state.username,
        "demo": PUBLIC,
        "reader": "qa" if app.state.store.model.reader else "sentences",
        "gemini": not PUBLIC and bool(os.getenv("GEMINI_API_KEY")),
        "ocr": bool(TESS),
        "judge": not PUBLIC
        and bool(find_spec("ragas") and os.getenv("GEMINI_API_KEY")),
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
    app.state.accounts.purge_file(req.state.history_owner, doc)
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
    ids: list[str] | None = Field(default=None, max_length=1000)
    history: list[str] = Field(default_factory=list, max_length=6)
    thread: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    page: int | None = Field(default=None, ge=1, le=500)
    filename: str = Field("", max_length=190)
    multihop: bool = False
    method: str = Field(default="rerank", pattern=r"^(bm25|vector|hybrid|rerank)$")
    gemini: bool = False


def answer(req, body):
    start = time.perf_counter()
    if not body.question.strip():
        raise ValueError("Enter a question.")
    if PUBLIC and body.gemini:
        raise ValueError("Cloud mode is disabled on the sample site.")
    store = app.state.store
    accounts = app.state.accounts
    history = body.history
    owner = req.state.history_owner
    key = body.thread or uuid.uuid4().hex
    if body.thread and not PUBLIC:
        turns = accounts.history(owner, key)
        if not turns:
            raise KeyError(key)
        history = [x["question"] for x in turns[-6:]]
    rows, _ = store.scope(req.state.owner, body.ids)
    if body.filename or body.page:
        subset = [
            i
            for i, r in enumerate(rows)
            if body.filename.casefold() in r["name"].casefold()
            and (body.page is None or r["page"] == body.page)
        ]
        if not subset:
            raise ValueError("No passages match the selected file and page.")
        rows = SearchScope([rows[i] for i in subset], rows.vectors[subset])
    q = expand(rewrite(body.question, [p[:450] for p in history]))
    ready = time.perf_counter()
    yield {"status": "Searching selected passages"}
    ranks, cache = rows.search(q, store.model, body.method)
    hits = ranks[body.method]
    tools = []
    message = ""
    if body.multihop:
        hits = bridge(rows, q, hits)
        tools.append("linked search")
    # Resolve each operand against its own retrieved evidence.
    codes = list(dict.fromkeys(x.casefold() for x in CODE.findall(q)))
    # Bound extra searches to five roles, even on long pasted questions.
    pay_group = 3 <= len(codes) <= 5 and MONEY.search(q)
    if not body.gemini and (len(codes) == 2 or pay_group):
        linked = []
        for code in codes:
            if MONEY.search(q):
                sub = f"{code} monthly stipend pay per month duration"
            elif DUE.search(q):
                sub = f"{code} application closing date deadline"
            else:
                sub = " ".join(
                    CODE.sub(
                        lambda m: m[0] if m[0].casefold() == code else "", q
                    ).split()
                )
            part, _ = rows.search(sub, store.model, body.method)
            # A multilingual ranking can put the operand below the first two hits.
            # Check all five within the same authorized selection and page filter.
            linked.extend(
                r for r in part[body.method] if code in identifiers(r["text"])
            )
        unique = {
            r["id"]: r
            for r in [*hits, *linked]
            if identifiers(r["text"]).intersection(codes)
        }
        hits = list(unique.values())
        tools.append("per-code search")
    searched = time.perf_counter()
    yield {"status": "Checking evidence"}
    calc = (common_languages(q, hits) or compare(q, hits)) if not body.gemini else None
    if calc:
        message, claims, used = calc
        tools.extend(used)
    elif body.gemini and hits:
        try:
            claims = generated(q, hits)
        except Exception as exc:
            raise HTTPException(
                502, "Gemini could not respond. Check your key, model and quota."
            ) from exc
    else:
        claims = local_answer(q, hits, reader=store.model.reader)
    claims = validate(claims, hits, not body.gemini)
    if (
        not claims
        and store.model.mode == "multi"
        and hits
        and hits[0]["cosine"] >= 0.55
        and not body.gemini
        and not codes
    ):
        from .search import source
        from .documents import tidy

        text = tidy(hits[0]["text"])[:600]
        claims = [{"text": text, "source": source(hits[0], text)}]
        message = "Closest passage. Please check the source."
        tools.append("multilingual passage")
    direct = calculator(body.question) if not body.gemini else None
    if direct:
        claims = []
        message = direct
        tools = ["calculator"]
    if not claims and not direct:
        message = "I couldn’t find enough evidence in the selected documents. Try a different question or select more files."
    margin = claims[0].get("margin") if claims else None
    confidence = (
        "No answer"
        if not claims
        else "Review sources"
        if "conflict" in tools
        else "Source calculation"
        if calc
        else "Quoted evidence"
    )
    calibration = None
    if margin is not None:
        confidence = (
            "Lower" if margin < 3 else "Medium" if margin < 7 else "Higher"
        ) + " span score"
        counts = ("17/33", "60/88", "148/171")
        calibration = f"On separate SQuAD training paragraphs, {counts[sum(margin >= v for v in (3, 7))]} spans in this score band matched a reference. This is a group result."
    elapsed = time.perf_counter()
    result = {
        "answer": "\n".join(filter(None, [message, *[x["text"] for x in claims]])),
        "summary": message if claims else "",
        "question": body.question,
        "thread": key,
        "ids": body.ids,
        "claims": claims,
        "query": q,
        "abstained": not claims and not direct,
        "confidence": "User-supplied numbers" if direct else confidence,
        "calibration": calibration,
        "tools": tools,
        "cache": cache,
        "timings": {
            "scope": round(1000 * (ready - start), 1),
            "retrieval": round(1000 * (searched - ready), 1),
            "answer": round(1000 * (elapsed - searched), 1),
        },
        "trace": [
            {k: d[k] for k in ("name", "page", "label", "cosine", "bm25", "rerank")}
            for d in hits
        ],
        "method": body.method,
        "elapsed": round(1000 * (elapsed - start)),
        "gemini": body.gemini,
    }
    if not PUBLIC:
        with store.lock:
            valid = {d["id"] for d in store.documents(req.state.owner)}
            if any(r["doc_id"] not in valid for r in rows):
                raise KeyError("Deleted source")
            accounts.remember(owner, key, result)
    with accounts.lock:
        accounts.stats.update(
            [
                "requests",
                "cache_" + cache,
                "abstained" if not claims and not direct else "answered",
            ]
        )
    LOG.info(
        "sift %s",
        json.dumps(
            {
                k: result[k]
                for k in ("elapsed", "timings", "cache", "method", "abstained")
            }
        ),
    )
    yield {"result": result}


@app.post("/api/chat")
def ask(req: Request, body: Ask):
    return list(answer(req, body))[-1]["result"]


@app.post("/api/chat/stream")
def stream(req: Request, body: Ask):
    def chunks():
        try:
            for event in answer(req, body):
                if "result" in event:
                    for part in re.findall(r"\S+\s*", event["result"]["answer"]):
                        yield json.dumps({"text": part}) + "\n"
                yield json.dumps(event) + "\n"
        except (ValueError, KeyError, HTTPException) as exc:
            detail = (
                exc.detail
                if isinstance(exc, HTTPException)
                else "Source or chat unavailable"
                if isinstance(exc, KeyError)
                else str(exc)
            )
            yield json.dumps({"error": detail}) + "\n"

    return StreamingResponse(
        chunks(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
    )


@app.get("/api/metrics")
def metrics():
    with app.state.accounts.lock:
        return dict(app.state.accounts.stats)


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
