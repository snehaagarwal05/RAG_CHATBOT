"""Evaluate the unmodified local Sift pipeline on SQuAD 2.0."""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name, value in {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}.items():
    os.environ[name] = value

from scripts.squad_data import OWNER, index_corpus, model, sample


def source_id(row):
    return f"{Path(row['name']).stem}/{row['page']}"


def worker(index, queries, spool):
    """Each process opens its own local copy of the same closed index."""
    from backend.search import local_answer, ranking, rewrite
    from backend.store import Store

    store = Store(index, model())
    try:
        rows, filt = store.scope(OWNER, None)
        if len({r["doc_id"] for r in rows}) != 120:
            raise ValueError("Search must include all 120 documents")
        with spool.open("x", encoding="utf-8") as out:
            start = time.perf_counter()
            for i, (qid, question) in enumerate(queries, 1):
                t0 = time.perf_counter()
                q = rewrite(question, [])
                sem = store.similarities(q, filt)
                ranks = ranking(q, rows, sem, store.model, True)
                t2 = time.perf_counter()
                claims = local_answer(q, ranks["rerank"])
                t3 = time.perf_counter()
                row = {
                    "id": qid,
                    "rankings": {
                        key: [source_id(r) for r in hits] for key, hits in ranks.items()
                    },
                    "prediction": " ".join(c["text"] for c in claims),
                    "citations": [source_id(c["source"]) for c in claims],
                    "retrieval_ms": round((t2 - t0) * 1000, 3),
                    "extract_ms": round((t3 - t2) * 1000, 3),
                }
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                if i % 25 == 0 or i == 1 or i == len(queries):
                    print(
                        f"{spool.name}: {i}/{len(queries)} in {time.perf_counter() - start:.1f}s",
                        flush=True,
                    )
    finally:
        store.close()


def run_workers(work, cases, workers):
    queries = [(case["id"], case["question"]) for case in cases]
    spools = [work / f"worker-{i}.jsonl" for i in range(workers)]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        jobs = []
        for i, spool in enumerate(spools):
            index = work / f"index-{i}"
            shutil.copytree(work / "idx", index)
            jobs.append(pool.submit(worker, index, queries[i::workers], spool))
        for job in jobs:
            job.result()
    return spools


def check_negatives(folder, cases, output):
    """Separate diagnostic, restricted to the paragraph SQuAD marked unanswerable."""
    from qdrant_client import models

    from backend.search import local_answer, ranking, rewrite
    from backend.store import Store

    store = Store(folder, model())
    try:
        rows, _ = store.scope(OWNER, None)
        by_source = {}
        for row in rows:
            by_source.setdefault(source_id(row), []).append(row)
        with output.open("x", encoding="utf-8") as out:
            for case in cases:
                if not case["is_impossible"]:
                    continue
                key = f"{case['doc']}/{case['section']}"
                group = by_source[key]
                filt = store._filter(OWNER, [group[0]["doc_id"]])
                filt.must.append(
                    models.FieldCondition(
                        key="page", match=models.MatchValue(value=case["section"])
                    )
                )
                q = rewrite(case["question"], [])
                sem = store.similarities(q, filt)
                if set(sem) - {r["id"] for r in group} or not sem:
                    raise ValueError("Paragraph filter mismatch")
                ranks = ranking(q, group, sem, store.model, True)
                declined = not local_answer(q, ranks["rerank"])
                print(
                    json.dumps({"id": case["id"], "declined": declined}),
                    file=out,
                    flush=True,
                )
    finally:
        store.close()


def main():
    from scripts.squad_scores import publish, verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        choices=(1, 2),
        default=2,
        help="Independent processes using identical copies of the index",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data" / "squad2",
        help="Cache for the two official release files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "squad2-run",
        help="New directory for CSVs and summary, or a report to verify",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute aggregate scores from a report offline",
    )
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
        return
    if args.output.exists():
        parser.error("Choose a new --output directory so an earlier run stays intact.")
    articles, cases = sample(args.dataset)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        index_corpus(articles, work / "idx")
        paths = run_workers(work, cases, args.workers)
        controls = work / "control.jsonl"
        check_negatives(work / "idx", cases, controls)
        publish(
            args.output, articles, cases, work / "idx", paths, controls, args.workers
        )
    verify(args.output)


if __name__ == "__main__":
    main()
