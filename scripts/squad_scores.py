"""Score public paragraph identifiers and local answers, never emit passage text."""

import csv
import hashlib
import json
import math
import os
import platform
import re
import sqlite3
import statistics
import string
from collections import Counter
from importlib.metadata import version

from scripts.squad_data import HASHES, ROOT, SEED

MODES = ("bm25", "vector", "hybrid", "rerank")


def normalize(text):
    # Same lowercasing, ASCII punctuation, English articles and whitespace as SQuAD.
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", clean).split())


def answer_scores(text, answers):
    prediction = normalize(text)
    refs = [s for a in answers if (s := normalize(a["text"]))]
    if not refs:
        raise ValueError("Missing normalized reference")
    if not prediction:
        return 0, 0.0, 0
    tokens = prediction.split()
    bag = Counter(tokens)
    f1 = 0.0
    for ref in refs:
        expected = ref.split()
        overlap = sum((bag & Counter(expected)).values())
        f1 = max(f1, 2 * overlap / (len(tokens) + len(expected)))
    span = any(f" {r} " in f" {prediction} " for r in refs)
    return int(prediction in refs), round(f1, 8), int(span)


def scored_row(case, result, controls):
    row = {
        "id": case["id"],
        "source": f"{case['doc']}/{case['section']}",
        "answerable": int(not case["is_impossible"]),
    }
    for mode in MODES:
        row[mode] = " ".join(result["rankings"][mode])
    row["cited"] = " ".join(result["citations"])
    row["declined"] = int(not result["prediction"])
    row["control_declined"] = int(controls[case["id"]]) if case["is_impossible"] else ""
    if case["is_impossible"]:
        row.update(em="", token_f1="", span_found="")
    else:
        em, f1, span = answer_scores(result["prediction"], case["answers"])
        row.update(em=em, token_f1=f1, span_found=span)
    if "quotes" in result:
        if len(result["quotes"]) != len(result["citations"]):
            raise ValueError("Missing quote or citation")
        row["gold_quote_span"] = (
            ""
            if case["is_impossible"]
            else int(
                any(
                    source == row["source"] and answer_scores(quote, case["answers"])[2]
                    for source, quote in zip(result["citations"], result["quotes"])
                )
            )
        )
    for key in ("retrieval_ms", "extract_ms"):
        row[key] = result[key]
    return row


def first_match(row, mode, article=False):
    key = row["source"]
    for i, source in enumerate(row[mode].split(), 1):
        if source == key or (article and source.split("/")[0] == key.split("/")[0]):
            return i
    return 0


def aggregate(rows):
    pos = [r for r in rows if int(r["answerable"])]
    neg = [r for r in rows if not int(r["answerable"])]
    out = {"queries": len(rows), "answerable": len(pos), "negative_probes": len(neg)}
    retrieval = {}
    for mode in MODES:
        ranks = [first_match(r, mode) for r in pos]
        articles = [first_match(r, mode, True) for r in pos]
        retrieval[mode] = {
            "paragraph_hit1": sum(i == 1 for i in ranks),
            "paragraph_hit5": sum(bool(i) for i in ranks),
            "paragraph_mrr5": round(
                statistics.mean(1 / i if i else 0 for i in ranks), 6
            ),
            "article_hit1": sum(i == 1 for i in articles),
            "article_hit5": sum(bool(i) for i in articles),
        }
    out["retrieval_counts"] = retrieval
    out["local_answer"] = {
        "answered": len(pos) - sum(int(r["declined"]) for r in pos),
        "exact_match": sum(int(r["em"]) for r in pos),
        "mean_token_f1": round(statistics.mean(float(r["token_f1"]) for r in pos), 6),
        "span_found": sum(int(r["span_found"]) for r in pos),
        "gold_cited": sum(r["source"] in r["cited"].split() for r in pos),
        "span_plus_citation": sum(
            int(r["span_found"]) and r["source"] in r["cited"].split() for r in pos
        ),
        "negative_declined_open": sum(int(r["declined"]) for r in neg),
        "negative_declined_control": sum(int(r["control_declined"]) for r in neg),
    }
    if "gold_quote_span" in rows[0]:
        out["local_answer"]["gold_quote_span"] = sum(
            int(r["gold_quote_span"]) for r in pos
        )
        times = sorted(float(r["extract_ms"]) for r in rows)
        out["extract_ms"] = {
            "median": round(statistics.median(times), 2),
            "p95": times[math.ceil(0.95 * len(rows)) - 1],
        }
    timings = sorted(float(r["retrieval_ms"]) for r in rows)
    out["retrieval_ms"] = {
        "median": round(statistics.median(timings), 2),
        "p95": timings[math.ceil(0.95 * len(rows)) - 1],
    }
    return out


def summarize(rows):
    return {
        split: aggregate(
            [r for r in rows if split == "all" or r["source"].startswith(split + "-")]
        )
        for split in ("all", "dev", "train")
    }


def read_results(paths):
    data = {}
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                result = json.loads(line)
                if result["id"] in data:
                    raise ValueError("Duplicate result ID")
                data[result["id"]] = result
    return data


def write_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def publish(output, articles, cases, index, paths, control_file, workers):
    predictions = read_results(paths)
    controls = {k: v["declined"] for k, v in read_results([control_file]).items()}
    if set(predictions) != {c["id"] for c in cases} or set(controls) != {
        c["id"] for c in cases if c["is_impossible"]
    }:
        raise ValueError("Incomplete or unexpected predictions")
    rows = [scored_row(c, predictions[c["id"]], controls) for c in cases]
    db = sqlite3.connect(
        (index / "library.db").resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        counts = {
            name: (sections, chunks)
            for name, sections, chunks in db.execute(
                "SELECT name,count,parts FROM docs"
            )
        }
    finally:
        db.close()
    catalog = []
    for key, doc in articles.items():
        sections, chunks = counts[key + ".txt"]
        if len(doc["contexts"]) != sections:
            raise ValueError("Article size differs from index")
        catalog.append(
            {
                "doc": key,
                "title": doc["title"],
                "paragraphs": sections,
                "chunks": chunks,
            }
        )
    from backend.reader import REPO, REVISION

    summary = {
        "reader": {"model": REPO, "revision": REVISION}
        if os.getenv("SIFT_READER", "qa") == "qa"
        else "sentences",
        "dataset": "SQuAD 2.0",
        "seed": SEED,
        "source_sha256": HASHES,
        "workers": workers,
        "documents": len(articles),
        "paragraphs": sum(d["paragraphs"] for d in catalog),
        "chunks": sum(d["chunks"] for d in catalog),
        "runtime": {
            "python": platform.python_version(),
            "system": platform.system(),
            **{
                lib: version(lib)
                for lib in (
                    "fastembed",
                    "numpy",
                    "onnxruntime",
                    "qdrant-client",
                    "tokenizers",
                )
            },
        },
        "backend_sha256": {
            f: hashlib.sha256((ROOT / "backend" / f).read_bytes()).hexdigest()
            for f in ("documents.py", "search.py", "store.py", "reader.py")
        },
        "metrics": summarize(rows),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "articles.csv", catalog)
    write_csv(output / "queries.csv", rows)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def verify(output, *, verbose=True):
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    with (output / "articles.csv").open(encoding="utf-8", newline="") as f:
        articles = list(csv.DictReader(f))
    with (output / "queries.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    docs = {a["doc"]: int(a["paragraphs"]) for a in articles}
    valid_sources = {f"{k}/{i + 1}" for k, n in docs.items() for i in range(n)}
    if (
        len(docs) != 120
        or len(articles) != 120
        or len({a["title"] for a in articles}) != 120
        or sum(docs.values()) != summary["paragraphs"]
        or summary["documents"] != len(docs)
        or sum(int(a["chunks"]) for a in articles) != summary["chunks"]
    ):
        raise ValueError("Unexpected document manifest")
    totals = Counter()
    for r in rows:
        if r["source"] not in valid_sources or r["answerable"] not in {"0", "1"}:
            raise ValueError("Invalid source or label")
        for column in (*MODES, "cited"):
            ids = r[column].split()
            if len(ids) > 5 or not set(ids) <= valid_sources:
                raise ValueError(f"Invalid {column} references")
        if not set(r["cited"].split()) <= set(r["rerank"].split()):
            raise ValueError("Citation outside retrieved evidence")
        if r["declined"] != str(int(not r["cited"])):
            raise ValueError("Citation and abstention mismatch")
        for column in ("retrieval_ms", "extract_ms"):
            duration = float(r[column])
            if duration < 0 or not math.isfinite(duration):
                raise ValueError("Invalid duration")
        if "gold_quote_span" in r:
            if r["answerable"] == "1":
                if r["gold_quote_span"] not in {"0", "1"} or (
                    r["gold_quote_span"] == "1"
                    and r["source"] not in r["cited"].split()
                ):
                    raise ValueError("Invalid reference in evidence")
            elif r["gold_quote_span"]:
                raise ValueError("Unexpected negative evidence score")
        if r["answerable"] == "1":
            if (
                r["control_declined"]
                or not 0 <= float(r["token_f1"]) <= 1
                or not 0 <= int(r["em"]) <= int(r["span_found"]) <= 1
            ):
                raise ValueError("Invalid answer metrics")
        elif r["control_declined"] not in {"0", "1"} or any(
            r[k] for k in ("em", "span_found", "token_f1")
        ):
            raise ValueError("Invalid control")
        totals[(r["source"].split("/")[0], r["answerable"])] += 1
    if len({r["id"] for r in rows}) != 1440 or any(
        totals[(d, "1")] != 10 or totals[(d, "0")] != 2 for d in docs
    ):
        raise ValueError("Unexpected sample counts")
    if summarize(rows) != summary["metrics"]:
        raise ValueError("Reported and recomputed metrics disagree")
    if verbose:
        print("Verified 120 articles and 1,440 query rows")
        print(json.dumps(summary["metrics"]["all"], indent=2))
