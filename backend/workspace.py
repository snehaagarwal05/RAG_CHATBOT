"""Account sessions, conversation storage and bounded single-process jobs."""

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import HTTPException

LIFE = 7 * 86400
PASSWORDS = PasswordHasher()
USER = re.compile(r"[a-z0-9_.-]{3,40}")


class Workspace:
    """Use Postgres for shared account metadata or SQLite for a local installation."""

    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.pg = bool(os.getenv("DATABASE_URL"))
        if self.pg:
            import psycopg

            self.db = psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5)
        else:
            self.db = sqlite3.connect(folder / "accounts.db", check_same_thread=False)
        key = os.getenv("SIFT_SECRET")
        if not key:
            path = folder / ".signing"
            if not path.exists():
                with os.fdopen(
                    os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w"
                ) as out:
                    out.write(secrets.token_hex(48))
            key = path.read_text().strip()
        if len(key) < 32:
            raise RuntimeError("SIFT_SECRET needs at least 32 characters")
        self.key = key
        self.cache = None
        if os.getenv("REDIS_URL"):
            from redis import Redis

            self.cache = Redis.from_url(
                os.environ["REDIS_URL"], socket_timeout=2, socket_connect_timeout=2
            )
            self.cache.ping()
        self.rates = OrderedDict()
        self.jobs = OrderedDict()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="index")
        self.stats = Counter()
        with self.transaction() as sql:
            sql(
                "CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, uid TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)"
            )
            sql(
                "CREATE TABLE IF NOT EXISTS sessions (sid TEXT PRIMARY KEY, uid TEXT NOT NULL, expires BIGINT NOT NULL)"
            )
            sql(
                "CREATE TABLE IF NOT EXISTS turns (id TEXT PRIMARY KEY, owner TEXT NOT NULL, thread TEXT NOT NULL, created BIGINT NOT NULL, data TEXT NOT NULL)"
            )
            sql(
                "CREATE INDEX IF NOT EXISTS turns_owner ON turns(owner, thread, created)"
            )

    @contextmanager
    def transaction(self):
        with self.lock:
            try:
                yield lambda q, args=(): self.db.execute(
                    q.replace("?", "%s") if self.pg else q, args
                )
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise

    def login(self, name, password, signup=False):
        name = name.strip().casefold()
        if not USER.fullmatch(name) or not 10 <= len(password) <= 128:
            raise ValueError(
                "Use 3–40 letters, digits, dots, underscores or hyphens and a password of 10–128 characters."
            )
        if signup:
            uid = uuid.uuid4().hex
            hashed = PASSWORDS.hash(password)
            with self.transaction() as sql:
                if not sql(
                    "INSERT INTO users VALUES(?,?,?) ON CONFLICT(name) DO NOTHING",
                    (name, uid, hashed),
                ).rowcount:
                    raise HTTPException(409, "Username unavailable")
        else:
            with self.transaction() as sql:
                rec = sql(
                    "SELECT uid,password_hash FROM users WHERE name=?", (name,)
                ).fetchone()
            if not rec:
                PASSWORDS.hash(password)
                raise HTTPException(401, "Invalid credentials")
            uid, hashed = rec
            try:
                PASSWORDS.verify(hashed, password)
            except VerifyMismatchError as exc:
                raise HTTPException(401, "Invalid credentials") from exc
        now = int(time.time())
        sid = uuid.uuid4().hex
        with self.transaction() as sql:
            sql("DELETE FROM sessions WHERE expires<=?", (now,))
            sql("INSERT INTO sessions VALUES(?,?,?)", (sid, uid, now + LIFE))
        return jwt.encode(
            dict(
                sub=uid, jti=sid, exp=now + LIFE, iat=now, iss="sift", aud="workspace"
            ),
            self.key,
            algorithm="HS256",
        )

    def identify(self, token, revoke=False):
        if not token:
            return None
        try:
            data = jwt.decode(
                token,
                self.key,
                algorithms=["HS256"],
                issuer="sift",
                audience="workspace",
                options={"require": ["exp", "iat", "sub", "jti"]},
            )
        except jwt.InvalidTokenError:
            return None
        with self.transaction() as sql:
            args = (data["jti"], data["sub"])
            if revoke:
                sql("DELETE FROM sessions WHERE sid=? AND uid=?", args)
                return None
            row = sql(
                "SELECT name FROM users JOIN sessions USING(uid) WHERE sid=? AND uid=? AND expires>?",
                (*args, int(time.time())),
            ).fetchone()
            return ("user-" + data["sub"], row[0]) if row else None

    def limit(self, key, maximum):
        clock = int(time.time()) // 60
        k = "sift:" + str(clock) + ":" + hashlib.sha256(key.encode()).hexdigest()
        if self.cache:
            with self.cache.pipeline() as pipe:
                count = pipe.incr(k).expire(k, 120).execute()[0]
        else:
            with self.lock:
                count = self.rates[k] = self.rates.get(k, 0) + 1
                if len(self.rates) > 12000:
                    self.rates.popitem(last=False)
        return count <= maximum

    def remember(self, owner, thread, turn):
        with self.transaction() as sql:
            sql(
                "INSERT INTO turns VALUES(?,?,?,?,?)",
                (
                    uuid.uuid4().hex,
                    owner,
                    thread,
                    time.time_ns(),
                    json.dumps(turn, ensure_ascii=False),
                ),
            )

    def history(self, owner, thread):
        with self.transaction() as sql:
            data = sql(
                "SELECT data FROM turns WHERE owner=? AND thread=? ORDER BY created DESC LIMIT 100",
                (owner, thread),
            ).fetchall()
        return [json.loads(r[0]) for r in reversed(data)]

    def threads(self, owner):
        with self.transaction() as sql:
            rows = sql(
                """SELECT thread, data FROM (
            SELECT thread,data,ROW_NUMBER() OVER(PARTITION BY thread ORDER BY created) AS rn,
            MAX(created) OVER(PARTITION BY thread) AS stamp FROM turns WHERE owner=?
            ) AS recent WHERE rn=1 ORDER BY stamp DESC LIMIT 50""",
                (owner,),
            ).fetchall()
        return [
            {"id": key, "title": json.loads(raw)["question"][:80]} for key, raw in rows
        ]

    def forget(self, owner, thread):
        with self.transaction() as sql:
            sql("DELETE FROM turns WHERE owner=? AND thread=?", (owner, thread))

    def purge_file(self, owner, doc):
        with self.transaction() as sql:
            sql(
                "DELETE FROM turns WHERE owner=? AND data LIKE ?",
                (owner, "%" + doc + "%"),
            )

    def submit(self, owner, fn, *args):
        with self.lock:
            if sum(not j.done() for _, j in self.jobs.values()) >= 12:
                raise HTTPException(429, "Indexing queue full. Try again shortly.")
            for k in list(self.jobs):
                if len(self.jobs) < 128:
                    break
                if self.jobs[k][1].done():
                    self.jobs.pop(k)
            key = uuid.uuid4().hex
            self.jobs[key] = (owner, self.pool.submit(fn, *args))
            return key

    def status(self, owner, key):
        with self.lock:
            user, job = self.jobs[key]
            if user != owner:
                raise KeyError(key)
            if not job.done():
                return {"state": "working"}
            if job.exception():
                error = job.exception()
                return {
                    "state": "failed",
                    "reason": str(error)[:160]
                    if isinstance(error, ValueError)
                    else "Indexing failed.",
                }
            return {"state": "ready", "id": job.result()}

    def close(self):
        self.pool.shutdown(wait=True)
        self.db.close()
        if self.cache:
            self.cache.close()
