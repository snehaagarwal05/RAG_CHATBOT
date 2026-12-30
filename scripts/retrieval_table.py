"""Compare saved top-five paragraph rankings on answerable SQuAD dev queries."""
import csv
from pathlib import Path


def scores(rows, method):
    ranks = []
    for row in rows:
        candidates = row[method].split()[:5]
        ranks.append(next((i for i, key in enumerate(candidates, 1)
                           if key == row["source"]), 0))
    hits = sum(bool(rank) for rank in ranks)
    return hits, sum(1 / rank for rank in ranks if rank) / len(rows)


def main():
    path = Path(__file__).resolve().parents[1] / "reports/squad2-v3/queries.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["source"].startswith("dev-") and r["answerable"] == "1"]
    if len(rows) != 350 or len({r["id"] for r in rows}) != 350:
        raise ValueError("Expected 350 distinct answerable development queries")
    print("| Ranking | Correct paragraph in top 5 | Hit@5 | MRR@5 |")
    print("|---|---:|---:|---:|")
    for key, name in [("bm25", "BM25"), ("vector", "Dense"),
                      ("hybrid", "Hybrid"), ("rerank", "Reranked")]:
        hits, mrr = scores(rows, key)
        print(f"| {name} | {hits}/{len(rows)} | {hits/len(rows):.1%} | {mrr:.3f} |")


if __name__ == "__main__":
    main()
