"""SQLite keeps originals and page text. Qdrant holds cosine-searchable chunks."""

import hashlib
import json
import sqlite3
import threading
import uuid

import numpy as np

from qdrant_client import QdrantClient, models

from .documents import chunk_pages, extract, tidy
from .search import SearchScope


class Store:
    def __init__(self, folder, model):
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.model = model
        self._snapshot = None
        self.db = sqlite3.connect(folder / "library.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS docs(
                id TEXT PRIMARY KEY, owner TEXT, name TEXT, digest TEXT, raw BLOB, pages TEXT,
                size INTEGER, parts INTEGER, count INTEGER, issues INTEGER, UNIQUE(owner,digest))""")
        self.vec = QdrantClient(path=str(folder / "vectors"))
        if not self.vec.collection_exists("passages"):
            self.vec.create_collection(
                "passages",
                vectors_config=models.VectorParams(
                    size=model.dim, distance=models.Distance.COSINE
                ),
            )

    def close(self):
        self._snapshot = None
        self.vec.close()
        self.db.close()

    def documents(self, owner):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT id,name,size,parts,count,issues FROM docs WHERE owner=? ORDER BY rowid",
                    (owner,),
                )
            ]

    def add(self, owner, name, raw):
        digest = hashlib.sha256(raw).hexdigest()
        with self.lock:
            prior = self.db.execute(
                "SELECT id FROM docs WHERE owner=? AND digest=?", (owner, digest)
            ).fetchone()
            if prior:
                return prior["id"]
            pages = extract(name, raw)
            chunks = chunk_pages(pages, self.model)
            if not chunks:
                raise ValueError("This file contains no readable passages.")
            embeddings = self.model.embed([c["text"] for c in chunks])
            identifier = uuid.uuid4().hex
            points = [
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector.tolist(),
                    payload={
                        **chunk,
                        "name": name,
                        "doc_id": identifier,
                        "owner": owner,
                    },
                )
                for chunk, vector in zip(chunks, embeddings)
            ]
            try:
                for start in range(0, len(points), 128):
                    self.vec.upsert("passages", points[start : start + 128], wait=True)
                with self.db:
                    self.db.execute(
                        "INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (
                            identifier,
                            owner,
                            name,
                            digest,
                            raw,
                            json.dumps(pages),
                            len(raw),
                            len(chunks),
                            len(pages),
                            sum(not p["text"].strip() for p in pages),
                        ),
                    )
            except Exception:
                self._purge(owner, identifier)
                raise
            self._snapshot = None
            return identifier

    def _filter(self, owner, ids):
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="owner", match=models.MatchValue(value=owner)
                ),
                models.FieldCondition(
                    key="doc_id", match=models.MatchAny(any=list(ids))
                ),
            ]
        )

    def _purge(self, owner, identifier):
        self.vec.delete(
            "passages",
            points_selector=models.FilterSelector(
                filter=self._filter(owner, [identifier])
            ),
            wait=True,
        )

    def delete(self, owner, identifier):
        with self.lock:
            if identifier not in {d["id"] for d in self.documents(owner)}:
                raise KeyError("Unknown document.")
            self._snapshot = None
            self._purge(owner, identifier)
            with self.db:
                self.db.execute(
                    "DELETE FROM docs WHERE owner=? AND id=?", (owner, identifier)
                )

    def page(self, owner, identifier, number):
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM docs WHERE owner=? AND id=?", (owner, identifier)
            ).fetchone()
            if not row or number < 1 or number > row["count"]:
                raise KeyError("Page unavailable.")
            return (
                row["name"],
                row["raw"],
                json.loads(row["pages"])[number - 1],
                row["count"],
            )

    def scope(self, owner, ids):
        with self.lock:
            valid = {r["id"] for r in self.documents(owner)}
            if ids is None:
                ids = sorted(valid)
            if not ids or not set(ids) <= valid:
                raise ValueError("Choose at least one available document.")
            # Bound memory to the last scope. Check access before every cache hit.
            key = (owner, frozenset(ids))
            filt = self._filter(owner, ids)
            if self._snapshot is not None and self._snapshot[0] == key:
                return self._snapshot[1], filt
            rows, vectors = [], {}
            cursor = None
            while True:
                items, cursor = self.vec.scroll(
                    "passages",
                    scroll_filter=filt,
                    offset=cursor,
                    limit=256,
                    with_payload=True,
                    with_vectors=True,
                )
                for item in items:
                    vectors[item.id] = np.asarray(item.vector, dtype="float32")
                    rows.append({**item.payload, "id": item.id})
                if cursor is None:
                    break
            rows.sort(key=lambda d: (d["name"], d["page"], d["text"]))
            # Read a bounded parent section after a child hit. Keep long pages local
            # to their matching chunk so a distant paragraph cannot supply evidence.
            grouped = {}
            for row in rows:
                grouped.setdefault(row["doc_id"], []).append(row)
            for doc_id, chunks in grouped.items():
                record = self.db.execute(
                    "SELECT pages FROM docs WHERE owner=? AND id=?", (owner, doc_id)
                ).fetchone()
                pages = json.loads(record["pages"])
                for row in chunks:
                    text = tidy(pages[row["page"] - 1]["text"])
                    if (
                        text != tidy(row["text"])
                        and len(text) <= 1800
                        and len(text.split()) <= 260
                    ):
                        row["parent"] = text
            matrix = np.stack([vectors[row["id"]] for row in rows])
            matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-10)
            snapshot = SearchScope(rows, matrix)
            self._snapshot = key, snapshot
            return snapshot, filt

    def similarities(self, query, filt):
        vector = self.model.embed([query], query=True)[0]
        with self.lock:
            hits = self.vec.query_points(
                "passages",
                query=vector.tolist(),
                query_filter=filt,
                limit=20,
                with_payload=False,
            ).points
        return {h.id: float(h.score) for h in hits}
