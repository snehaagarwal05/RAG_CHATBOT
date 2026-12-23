"""Independent retrieval and OCR diagnostics. No private uploads or hosted APIs."""

import csv
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.bridge import bridge
from backend.documents import extract
from backend.search import Model, SearchScope, ranking
from scripts.squad_data import sample

HF = "https://huggingface.co/datasets/"
XQUAD = HF + "google/xquad/resolve/51adfef1c1287aab1d2d91b5bead9bcfb9c68583/"
DATA = {
    "xquad.hi.parquet": XQUAD + "xquad.hi/validation-00000-of-00001.parquet",
    "xquad.en.parquet": XQUAD + "xquad.en/validation-00000-of-00001.parquet",
    "hot.parquet": HF
    + "hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
    "doc.parquet": HF
    + "vidore/docvqa_test_subsampled/resolve/49bf8f13e13c41dd8cdb0cae5314e31c1da1e0d6/data/test-00000-of-00001.parquet",
    "fin.json": "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json",
    "paper.tar.gz": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "pairs.parquet": HF
    + "sentence-transformers/natural-questions/resolve/f9e894e1081e206e577b4eaa9ee6de2b06ae6f17/pair/train-00000-of-00001.parquet",
}
CHECKS = {
    "xquad.hi.parquet": "e6c7be8500401994d4812db12380239b4ca844c21b650ebdd393d4aba045177e",
    "xquad.en.parquet": "e769714c0b750622a2a70e3b5250f6040ef8578e859dff0b9faf4612287e0083",
    "pairs.parquet": "8cfb5e5a7cb1cd09dbb035a581aa42ce5db5852acb3e70f070d89d7035887de9",
    "doc.parquet": "107326c08ad48c65d68b6aa6d83a57305949edf6ad568ced08094f0cbd5805d9",
    "hot.parquet": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    "fin.json": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    "paper.tar.gz": "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, url in DATA.items():
        p = folder / name
        if not p.exists():
            with (
                urlopen(url, timeout=240) as source,
                p.with_suffix(".part").open("wb") as dest,
            ):
                copyfileobj(source, dest)
            p.with_suffix(".part").replace(p)
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKS[name]:
                raise ValueError(f"Unexpected release file {name}")


def row(key, text, doc=None):
    return {"id": key, "doc_id": doc or key, "text": text}


def lexical(q, rows):
    scope = SearchScope(rows)
    scores = scope.score(q)
    return scope, [
        scope.by_id[k] for k in sorted(scores, key=scores.get, reverse=True)[:5]
    ]


def select(records, count, seen):
    for key, question, record in sorted(records, key=lambda t: digest("sift3|" + t[0])):
        clean = " ".join(question.casefold().split())
        if not clean or clean in seen:
            continue
        seen.add(clean)
        yield key, question, record
        count -= 1
        if not count:
            return
    raise ValueError("Insufficient distinct questions")


def diagnostics(folder, cases):
    seen = {" ".join(c["question"].casefold().split()) for c in cases}
    blocked = {c["id"] for c in cases}

    def read(name):
        return pq.read_table(folder / (name + ".parquet")).to_pylist()

    def result(task, k, q, docs, gold, hits, initial=None):
        keys = [r["id"] for r in hits]
        return dict(
            task=task,
            id=k,
            question_hash=digest(" ".join(q.casefold().split())),
            documents=docs,
            gold=sorted(gold),
            top5=keys,
            initial=[r["id"] for r in initial] if initial is not None else [],
        )

    model = Model("multi", Path(os.getenv("SIFT_MODELS", ROOT / "data/models")))
    hi = read("xquad.hi")
    aligned = {r["id"]: r for r in read("xquad.en")}
    selected = list(
        select(
            ((x["id"], x["question"], x) for x in hi if x["id"] not in blocked),
            900,
            seen,
        )
    )
    for lang, part in (("hi", selected[:450]), ("en", selected[450:])):
        docs = {digest(x["context"]): x["context"] for x in read("xquad." + lang)}
        rows = [row(k, t) for k, t in docs.items()]
        scope = SearchScope(rows, model.embed(list(docs.values())))
        print("Encoded", lang, len(docs), flush=True)
        embeddings = model.embed([q for _, q, _ in part], query=True)
        for (k, q, r), vec in zip(part, embeddings):
            target = r if lang == "hi" else aligned[k]
            scores = scope.vectors @ vec
            sem = {
                rows[i]["id"]: float(scores[i])
                for i in np.argsort(-scores, kind="stable")[:20]
            }
            hits = ranking(q, scope, sem, model, False)["vector"]
            yield result(
                "xquad_hi_" + lang, k, q, list(docs), {digest(target["context"])}, hits
            )
    del model
    for k, q, r in select(
        ((x["id"], x["question"], x) for x in read("hot")), 450, seen
    ):
        ctx = r["context"]
        rows = [
            row(digest(name), name + " " + " ".join(text))
            for name, text in zip(ctx["title"], ctx["sentences"])
        ]
        scope, first = lexical(q, rows)
        hits = bridge(scope, q, first)
        yield result(
            "hotpot",
            k,
            q,
            [r["id"] for r in rows],
            {digest(t) for t in r["supporting_facts"]["title"]},
            hits,
            first,
        )
    finance = json.loads((folder / "fin.json").read_text())
    for k, q, x in select(
        ((r["id"], r["qa"]["question"], r) for r in finance if r["qa"]["gold_inds"]),
        220,
        seen,
    ):
        rows = [
            row(f"text_{i}", t) for i, t in enumerate(x["pre_text"] + x["post_text"])
        ]
        rows.extend(
            row(f"table_{i}", " | ".join((x["table"][0] if i else []) + line))
            for i, line in enumerate(x["table"])
        )
        gold = set(x["qa"]["gold_inds"])
        if not gold <= {r["id"] for r in rows}:
            raise ValueError(k)
        _, hits = lexical(q, rows)
        yield result("finqa", k, q, [digest(x["filename"])], gold, hits)
    with tarfile.open(folder / "paper.tar.gz") as archive:
        papers = json.load(archive.extractfile("qasper-dev-v0.3.json"))

    def paragraphs(p):
        return [p["abstract"]] + [
            t for s in p["full_text"] for t in s["paragraphs"] if t.strip()
        ]

    eligible = []
    for pid, paper in papers.items():
        texts = paragraphs(paper)
        for item in paper["qas"]:
            evidence = {e for ref in item["answers"] for e in ref["answer"]["evidence"]}
            if evidence and evidence <= set(texts):
                eligible.append(
                    (item["question_id"], item["question"], (pid, texts, evidence))
                )
    for k, q, (pid, texts, evidence) in select(eligible, 150, seen):
        _, hits = lexical(q, [row(digest(t), t) for t in dict.fromkeys(texts)])
        yield result("qasper", k, q, [digest(pid)], {digest(t) for t in evidence}, hits)
    pairs = select(
        ((str(i), r["query"], r["answer"]) for i, r in enumerate(read("pairs"))),
        200,
        seen,
    )
    pairs = list(pairs)
    corpus = {digest(t): t for k, q, t in pairs}
    scope = SearchScope([row(k, t) for k, t in corpus.items()])
    for k, q, t in pairs:
        scores = scope.score(q)
        hits = [
            scope.by_id[j] for j in sorted(scores, key=scores.get, reverse=True)[:5]
        ]
        yield result("natural_questions", k, q, list(corpus), {digest(t)}, hits)
    # Hidden answers. Report OCR readability only, never QA accuracy.
    scanned = set()
    for batch in pq.ParquetFile(folder / "doc.parquet").iter_batches(2):
        for x in batch.to_pylist():
            name = x["image_filename"]
            if name in scanned:
                continue
            scanned.add(name)
            try:
                chars = len(extract("page.png", x["image"]["bytes"])[0]["text"])
            except ValueError:
                chars = 0
            yield dict(
                task="docvqa_ocr", id=name, documents=[digest(name)], characters=chars
            )
            if len(scanned) == 20:
                return


def summary(records):
    unique = set()
    scores = {}
    for task in sorted({r["task"] for r in records}):
        items = [r for r in records if r["task"] == task]
        docs = {k for r in items for k in r["documents"]}
        if task == "docvqa_ocr":
            scores[task] = dict(
                pages=len(items), nonempty=sum(bool(r["characters"]) for r in items)
            )
            continue
        unique.update(r["question_hash"] for r in items)
        scores[task] = dict(
            questions=len(items),
            source_units=len(docs),
            hit1=sum(bool(set(x["gold"]) & set(x["top5"][:1])) for x in items),
            hit5=sum(bool(set(x["gold"]) & set(x["top5"])) for x in items),
            all5=sum(set(x["gold"]) <= set(x["top5"]) for x in items),
        )
        if task == "hotpot":
            scores[task]["initial_all5"] = sum(
                set(x["gold"]) <= set(x["initial"]) for x in items
            )
    if len(unique) != 1920:
        raise ValueError("Incomplete evaluation or duplicate questions")
    return scores


def main():
    folder = Path(sys.argv[1])
    out = Path(sys.argv[2])
    fetch(folder)
    _, cases = sample(folder)
    records = []
    for r in diagnostics(folder, cases):
        if not records or records[-1]["task"] != r["task"]:
            print(r["task"], flush=True)
        records.append(r)
    scores = summary(records)
    out.mkdir(parents=True, exist_ok=False)
    fields = ["task", "id", "question_hash", "gold", "top5", "initial", "characters"]
    with (out / "domains.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    k: (" ".join(r[k]) if isinstance(r.get(k), list) else r.get(k, ""))
                    for k in fields
                }
            )
    (out / "domains.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(scores)


if __name__ == "__main__":
    main()
