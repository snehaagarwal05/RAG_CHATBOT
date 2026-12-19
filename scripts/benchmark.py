"""Use the exact same ranking pipeline as the web evaluation, with a disposable store."""

import argparse
import csv
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
load_dotenv(root / ".env")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def main():
    from backend.evaluate import evaluate
    from backend.search import Model
    from backend.store import Store

    parser = argparse.ArgumentParser()
    parser.add_argument("--lite", action="store_true")
    args = parser.parse_args()
    mode = "lite" if args.lite else "neural"
    cache = Path(os.getenv("SIFT_MODELS", root / "data" / "models"))
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp), Model(mode, cache))
        try:
            result = evaluate(store)
        finally:
            store.close()
    folder = root / "reports"
    folder.mkdir(exist_ok=True)
    base = folder / (mode + "-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    base.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["method", "hit_at_1", "recall_at_5", "precision_at_5", "all_pages_at_5"]
        )
        for method, m in result["metrics"].items():
            writer.writerow([method, m["hit1"], m["recall"], m["precision"], m["all5"]])
    print(json.dumps(result["metrics"], indent=2))
    print("Median time (ms)", result["median"])
    print("Correct refusals", result["refusals"], "out of", result["unknown"])
    print("Answerable questions skipped", result["missed"])
    print("Saved reports for", base.name)


if __name__ == "__main__":
    main()
