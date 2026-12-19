"""Single-process launcher with browser opening after successful startup."""

import argparse
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lite", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if args.lite:
        os.environ["SIFT_ENCODER"] = "lite"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import uvicorn
    from backend.main import MODE, app

    target = "http://127.0.0.1:" + str(args.port)
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", args.port))
        except OSError:
            print(
                "Port is occupied. If Sift is running, use its open window. Otherwise try python run.py --port 8050"
            )
            return 1
    if MODE != "lite":
        print(
            "Loading local AI models. The first launch downloads model weights. Keep this window open.",
            flush=True,
        )
    if not args.no_browser:

        def open_when_ready():
            for _ in range(1200):
                try:
                    with urllib.request.urlopen(
                        target + "/api/info", timeout=2
                    ) as result:
                        if result.status == 200:
                            print(
                                "Open "
                                + target
                                + " in your browser. Press Ctrl+C here to stop.",
                                flush=True,
                            )
                            webbrowser.open(target)
                            return
                except OSError:
                    pass
                time.sleep(0.7)

        threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run(
        app, host="127.0.0.1", port=args.port, log_level="info", access_log=False
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
