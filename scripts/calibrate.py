"""Measure span correctness by score band with separate, single-paragraph examples."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.reader import Reader
from scripts.squad_data import order, read_split, sample
from scripts.squad_scores import answer_scores


def fit(folder):
    articles, _ = sample(folder)
    reserved = {d["title"] for d in articles.values()}
    model = Reader(os.getenv("SIFT_MODELS", ROOT / "data/models"))
    pool = []
    for a in read_split(folder, "train"):
        if a["title"] in reserved:
            continue
        for p in a["paragraphs"]:
            if len(p["context"].split()) > 220:
                continue
            pool.extend((q, p["context"]) for q in p["qas"])
    bands = [dict(correct=0, n=0) for _ in range(3)]
    selected = []
    for negative, count in [(False, 300), (True, 100)]:
        choices = sorted(
            ((q, t) for q, t in pool if q["is_impossible"] == negative),
            key=lambda x: order("band|" + x[0]["id"]),
        )
        for q, t in choices[:count]:
            hit = model.extract(q["question"], [{"text": t}])
            band = None
            em = 0
            if hit:
                span = hit[1]
                band = sum(span.margin >= b for b in (3, 7))
                em = 0 if negative else answer_scores(span.text, q["answers"])[0]
                bands[band]["n"] += 1
                bands[band]["correct"] += em
            selected.append([q["id"], band, em])
    return {"bands": bands, "samples": selected}


if __name__ == "__main__":
    data = fit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(data["bands"])
