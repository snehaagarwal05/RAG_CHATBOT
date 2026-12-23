"""Bounded loopback concurrency diagnostic on the public sample workspace only."""

import asyncio
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def server(mode="lite", demo=True):
    with tempfile.TemporaryDirectory() as folder:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = {
            **os.environ,
            "SIFT_ENCODER": mode,
            "SIFT_DATA": folder,
            "SIFT_DEMO": str(int(demo)),
            "SIFT_HTTPS": "0",
            "GEMINI_API_KEY": "",
            "DATABASE_URL": "",
            "REDIS_URL": "",
            "SIFT_MODELS": os.getenv("SIFT_MODELS", str(ROOT / "data" / "models")),
        }
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=ROOT,
            env=env,
        )
        try:
            with httpx.Client(trust_env=False) as client:
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError("Startup failed")
                    try:
                        if client.get(url + "/healthz").is_success:
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.2)
                else:
                    raise TimeoutError("Server did not start")
            yield url
        finally:
            proc.terminate()
            proc.wait(30)


async def run(url, n, cases):
    ready = asyncio.Event()
    users = [
        httpx.AsyncClient(base_url=url, trust_env=False, timeout=90) for _ in range(n)
    ]

    async def send(i, client):
        sample = cases[i % len(cases)]
        await ready.wait()
        tick = time.perf_counter()
        try:
            res = await client.post("/api/chat", json={"question": sample["question"]})
            data = res.json()
            return {
                "status": res.status_code,
                "ms": round((time.perf_counter() - tick) * 1000, 2),
                "id": sample["id"],
                "cache": data.get("cache"),
                "answered": bool(data.get("claims")),
            }
        except httpx.RequestError:
            return {
                "status": 0,
                "id": sample["id"],
                "ms": round((time.perf_counter() - tick) * 1000, 2),
            }

    try:
        await asyncio.gather(*(client.get("/api/info") for client in users))
        jobs = [asyncio.create_task(send(i, client)) for i, client in enumerate(users)]
        await asyncio.sleep(0)
        ready.set()
        results = await asyncio.gather(*jobs)
    finally:
        await asyncio.gather(*(client.aclose() for client in users))
    times = sorted(x["ms"] for x in results)
    return {
        "clients": n,
        "http_200": sum(x["status"] == 200 for x in results),
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": times[math.ceil(n * 0.95) - 1],
        "rows": results,
    }


if __name__ == "__main__":
    cases = json.loads((ROOT / "sample/questions.json").read_text())
    mode = sys.argv[1] if len(sys.argv) > 1 else "lite"
    with server(mode) as url:
        output = {
            "mode": mode,
            "bursts": [asyncio.run(run(url, n, cases)) for n in (10, 25, 50)],
        }
    Path(sys.argv[2] if len(sys.argv) > 2 else "load.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print([(x["clients"], x["http_200"], x["p95_ms"]) for x in output["bursts"]])
