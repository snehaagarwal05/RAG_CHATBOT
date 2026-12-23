"""Fixed article-level sample of SQuAD 2.0. No labels are added to the index."""

import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"
HASHES = {
    "dev": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    "train": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
}
OWNER = "sift-squad2"
SEED = "sift-squad2-v1"


def order(value):
    return hashlib.sha256((SEED + "|" + value).encode()).hexdigest()


def read_split(directory, split):
    name = f"{split}-v2.0.json"
    path = directory / name
    if not path.exists():
        with urlopen(BASE + name, timeout=120) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[split]:
        raise ValueError(f"{name} differs from the pinned SQuAD 2.0 release")
    if not path.exists():
        path.write_bytes(raw)
    return json.loads(raw)["data"]


def sample(directory):
    """Use all 35 dev articles, then 85 eligible train articles in hash order."""
    directory.mkdir(parents=True, exist_ok=True)
    articles, cases, titles, questions = {}, [], set(), set()
    for split, target in (("dev", 35), ("train", 85)):
        count = 0
        for article in sorted(
            read_split(directory, split), key=lambda a: order(a["title"])
        ):
            title = article["title"]
            if title.casefold() in titles:
                continue
            paragraphs = article["paragraphs"]
            key = f"{split}-{count + 1:03}"
            selected, pending = [], set()
            for impossible, limit in [(False, 10), (True, 2)]:
                options = [
                    (i, q)
                    for i, p in enumerate(paragraphs, 1)
                    for q in p["qas"]
                    if q["is_impossible"] == impossible
                ]
                used = set()
                for i, q in sorted(options, key=lambda pair: order(pair[1]["id"])):
                    norm = " ".join(q["question"].casefold().split())
                    if i in used or norm in questions or norm in pending or not norm:
                        continue
                    selected.append(dict(doc=key, section=i, **q))
                    used.add(i)
                    pending.add(norm)
                    if len(used) == limit:
                        break
            if len(selected) < 12:
                continue
            contexts = [p["context"] for p in paragraphs]
            if any("\f" in s or not s.strip() for s in contexts):
                raise ValueError(f"Invalid paragraph boundary in {key}")
            for case in selected:
                if bool(case["answers"]) == case["is_impossible"]:
                    raise ValueError(f"Invalid answerability in {case['id']}")
                for answer in case["answers"]:
                    start = answer["answer_start"]
                    if not contexts[case["section"] - 1].startswith(
                        answer["text"], start
                    ):
                        raise ValueError(f"Invalid answer offset in {case['id']}")
            articles[key] = {"title": title, "contexts": contexts}
            cases.extend(selected)
            titles.add(title.casefold())
            questions.update(pending)
            count += 1
            if count == target:
                break
        if count != target:
            raise ValueError(f"Insufficient eligible {split} articles")
    if len({q["id"] for q in cases}) != len(cases):
        raise ValueError("Duplicate SQuAD ID")
    return articles, sorted(cases, key=lambda q: order("run|" + q["id"]))


def model():
    from backend.search import Model

    return Model("neural", Path(os.getenv("SIFT_MODELS", ROOT / "data" / "models")))


def index_corpus(articles, folder):
    from backend.store import Store

    store = Store(folder, model())
    try:
        for idx, (key, doc) in enumerate(articles.items(), 1):
            store.add(OWNER, key + ".txt", "\f".join(doc["contexts"]).encode())
            if idx % 10 == 0:
                print(f"Indexed {idx}/{len(articles)} articles", flush=True)
        docs = store.documents(OWNER)
        if len(docs) != len(articles) or any(d["issues"] for d in docs):
            raise ValueError("Unexpected document count or unreadable section")
        print(
            "Documents, sections, chunks:",
            len(docs),
            sum(d["count"] for d in docs),
            sum(d["parts"] for d in docs),
            flush=True,
        )
    finally:
        store.close()
