"""Pair Sift runs by question ID to expose improvements and regressions."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.squad_scores import MODES, verify


def read(directory):
    verify(directory, verbose=False)
    meta = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with (directory / "queries.csv").open(encoding="utf-8", newline="") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    return meta, rows


def changes(pairs, condition):
    """Count both directions. A net gain alone can hide newly broken cases."""
    gained = lost = kept = 0
    for old, new in pairs:
        before, after = condition(old), condition(new)
        gained += int(after and not before)
        lost += int(before and not after)
        kept += int(before and after)
    return {
        "before": kept + lost,
        "after": kept + gained,
        "gained": gained,
        "lost": lost,
    }


def compare(old, new):
    if old.keys() != new.keys() or any(
        (r["source"], r["answerable"]) != (new[k]["source"], new[k]["answerable"])
        for k, r in old.items()
    ):
        raise ValueError("Question IDs or labels differ between reports")
    result = {}
    for split in ("all", "dev", "train"):
        pairs = [
            (r, new[k])
            for k, r in old.items()
            if split == "all" or r["source"].startswith(split + "-")
        ]
        pos = [(a, b) for a, b in pairs if a["answerable"] == "1"]
        neg = [(a, b) for a, b in pairs if a["answerable"] == "0"]
        result[split] = {
            "answerable": len(pos),
            "controls": len(neg),
            "changed_rankings": {m: sum(a[m] != b[m] for a, b in pairs) for m in MODES},
            "exact_match": changes(pos, lambda r: r["em"] == "1"),
            "exact_and_cited": changes(
                pos, lambda r: r["em"] == "1" and r["source"] in r["cited"].split()
            ),
            "span_found": changes(pos, lambda r: r["span_found"] == "1"),
            "gold_cited": changes(pos, lambda r: r["source"] in r["cited"].split()),
            "answered": changes(pos, lambda r: r["declined"] == "0"),
            "control_declined": changes(neg, lambda r: r["control_declined"] == "1"),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    a, old = read(args.before)
    b, new = read(args.after)
    if any(a[key] != b[key] for key in ("seed", "dataset", "source_sha256")) or (
        (args.before / "articles.csv").read_text(encoding="utf-8")
        != (args.after / "articles.csv").read_text(encoding="utf-8")
    ):
        raise ValueError("Dataset, sample or document manifest changed")
    print(json.dumps(compare(old, new), indent=2))


if __name__ == "__main__":
    main()
