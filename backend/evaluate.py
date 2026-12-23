"""Reproducible retrieval ablation on the same 12 fictional pages."""

import json
import statistics
import time
from pathlib import Path

from .search import local_answer, ranking

SAMPLES = Path(__file__).resolve().parents[1] / "sample"


def seed(store, owner):
    return [
        store.add(owner, path.name, path.read_bytes())
        for path in sorted(SAMPLES.glob("*.pdf"))
    ]


def evaluate(store):
    cases = json.loads((SAMPLES / "questions.json").read_text(encoding="utf-8"))
    owner = "fixed-evaluation"
    refs = seed(store, owner)
    rows, filt = store.scope(owner, refs)
    results = []
    for sample in cases:
        q = sample["question"]
        tick = time.perf_counter()
        sem = store.similarities(q, filt)
        ranks = ranking(q, rows, sem, store.model, True)
        took = round((time.perf_counter() - tick) * 1000, 1)
        expected = set(sample["pages"])
        scores = {}
        for mode, ranked in ranks.items():
            ids = [
                Path(d["name"]).stem.split("_")[-1] + "/p" + str(d["page"])
                for d in ranked
            ]
            got = expected.intersection(ids)
            scores[mode] = {
                "pages": ids,
                "hit1": int(bool(expected.intersection(ids[:1]))) if expected else None,
                "recall": len(got) / len(expected) if expected else None,
                "precision": len(got) / 5 if expected else None,
                "all5": int(got == expected) if expected else None,
            }
        final = ranks["rerank"]
        ans = local_answer(q, final, reader=store.model.reader)
        results.append(
            {
                **sample,
                "scores": scores,
                "elapsed": took,
                "abstained": not ans,
                "response": " ".join(a["text"] for a in ans),
                "contexts": [d["text"] for d in final],
            }
        )
    metrics = {}
    labeled = [r for r in results if r["pages"]]
    unknown = [r for r in results if not r["pages"]]
    for mode in ("bm25", "vector", "hybrid", "rerank"):
        metrics[mode] = {
            k: statistics.mean(r["scores"][mode][k] for r in labeled)
            for k in ("hit1", "recall", "precision", "all5")
        }
    return {
        "metrics": metrics,
        "results": results,
        "mode": store.model.mode,
        "reader": "qa" if store.model.reader else "sentences",
        "median": round(statistics.median(r["elapsed"] for r in results), 1),
        "n": len(labeled),
        "unknown": len(unknown),
        "refusals": sum(r["abstained"] for r in unknown),
        "missed": sum(r["abstained"] for r in labeled),
    }
