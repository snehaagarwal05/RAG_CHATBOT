"""Recompute the published v3 tables offline. No weights or API credentials required."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_squad import read, compare

REPORT = ROOT / "reports/squad2-v3"


def load(name):
    return json.loads((REPORT / name).read_text(encoding="utf8"))


def check(condition, label):
    if not condition:
        raise ValueError(f"Report mismatch in {label}")


def domains():
    with (REPORT / "domains.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    scores = load("domains.json")
    check({r["task"] for r in rows} == set(scores), "domain list")
    keys = [r["question_hash"] for r in rows if r["task"] != "docvqa_ocr"]
    check(len(set(keys)) == len(keys) == 1920 and all(keys), "question hashes")
    for name, table in scores.items():
        items = [r for r in rows if r["task"] == name]
        check(len({r["id"] for r in items}) == len(items), name + " ids")
        if name == "docvqa_ocr":
            check(
                len(items) == table["pages"] == 20
                and sum(int(x["characters"]) > 0 for x in items) == table["nonempty"],
                "scan coverage",
            )
            continue
        hits = [(set(x["gold"].split()), x["top5"].split()) for x in items]
        check(
            all(g and len(h) <= 5 and len(h) == len(set(h)) for g, h in hits),
            name + " labels",
        )
        check(len(hits) == table["questions"], name + " count")
        check(
            sum(bool(g.intersection(h[:1])) for g, h in hits) == table["hit1"],
            name + " hit1",
        )
        check(
            sum(bool(g.intersection(h)) for g, h in hits) == table["hit5"],
            name + " hit5",
        )
        check(sum(g.issubset(h) for g, h in hits) == table["all5"], name + " all5")
        if name == "hotpot":
            check(
                sum(
                    set(r["gold"].split()).issubset(r["initial"].split()) for r in items
                )
                == table["initial_all5"],
                "first pass",
            )
    print("Verified 1,920 retrieval diagnostics and 20 OCR extractions")


def other_checks(primary):
    bands = load("bands.json")
    ids = [r[0] for r in bands["samples"]]
    check(
        len(ids) == len(set(ids)) == 400 and not set(ids).intersection(primary),
        "independent bands",
    )
    for i, b in enumerate(bands["bands"]):
        matches = [em for _, band, em in bands["samples"] if band == i]
        check(len(matches) == b["n"] and sum(matches) == b["correct"], "band " + str(i))
    for mode in ("neural", "lite"):
        report = load("load-" + mode + ".json")
        check(
            report["mode"] == mode
            and [b["clients"] for b in report["bursts"]] == [10, 25, 50],
            mode,
        )
        for burst in report["bursts"]:
            rows = burst["rows"]
            times = sorted(r["ms"] for r in rows)
            n = len(times)
            check(
                n == burst["clients"]
                and sum(r["status"] == 200 for r in rows) == burst["http_200"],
                mode + " HTTP",
            )
            check(
                round(statistics.median(times), 2) == burst["median_ms"]
                and times[math.ceil(0.95 * n) - 1] == burst["p95_ms"],
                mode + " timings",
            )
    audit = load("ragas.json")["rows"]
    check([a["id"] for a in audit] == ["Q01", "Q02", "Q03"], "local judge ids")
    for key in ("faithfulness", "relevance", "context_precision", "context_recall"):
        check(all(0 <= a[key] <= 1 for a in audit), "RAGAS " + key)
    print(
        "Checked 400 band samples, 170 HTTP records and the ranges of 12 judge scores"
    )


def main():
    meta, old = read(ROOT / "reports/squad2-qa")
    now, new = read(REPORT)
    check(
        all(meta[k] == now[k] for k in ["seed", "source_sha256", "dataset"]),
        "SQuAD release",
    )
    check(
        (REPORT / "articles.csv").read_bytes()
        == (ROOT / "reports/squad2-qa/articles.csv").read_bytes(),
        "article manifests",
    )
    check(
        len(new) == 1440 and compare(old, new) == load("comparison.json"),
        "paired results",
    )
    print("Verified 1,440 paired SQuAD scores")
    domains()
    other_checks(new)


if __name__ == "__main__":
    main()
