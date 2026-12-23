"""Run RAGAS locally on the first three answerable demo responses."""

import asyncio
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
from backend.evaluate import evaluate
from backend.judge import audit
from backend.store import Store
from scripts.squad_data import model

if __name__ == "__main__":
    path = Path(sys.argv[1])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder), model())
        try:
            result = evaluate(store)
            print("Local demo ready", flush=True)
            rows = asyncio.run(audit(result, store.model, gguf=path))
        finally:
            store.close()
    print(
        json.dumps(
            {
                "gguf_sha256": digest,
                "ragas": version("ragas"),
                "llama_cpp_python": version("llama-cpp-python"),
                "rows": rows,
            },
            indent=2,
        )
    )
