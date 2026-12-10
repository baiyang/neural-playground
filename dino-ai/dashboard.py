"""Local monitor for PPO training, sampled game frames and live policy demos."""

import argparse
import json
import secrets
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from game import ROOT


def serve(run, port):
    published_run = run == (ROOT / "runs/live-ppo").resolve()
    results = ROOT / "results"
    demo_process = None
    demo_lock = Lock()
    demo_dir = run / "demo-preview"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal demo_process
            if (
                self.path != "/demo"
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.send_error(400)
            origin = self.headers.get("Origin")
            if origin != f"http://{self.headers.get('Host')}" or urlsplit(
                origin
            ).hostname not in ("localhost", "127.0.0.1"):
                return self.send_error(403)
            with demo_lock:
                if demo_process is None or demo_process.poll() is not None:
                    model = ROOT / "weights/visual-ppo.zip"
                    if not published_run or not model.is_file():
                        checkpoints = sorted(
                            run.glob("ppo-*.zip"), key=lambda p: p.stat().st_mtime
                        )
                        model = run / "final.zip"
                        if not model.is_file() and checkpoints:
                            model = checkpoints[-1]
                    if not model.is_file():
                        return self.send_error(409, "Waiting for a checkpoint")
                    demo_dir.mkdir(parents=True, exist_ok=True)
                    (demo_dir / "live.json").unlink(missing_ok=True)
                    with (demo_dir / "player.log").open("w") as log:
                        demo_process = subprocess.Popen(
                            [
                                sys.executable,
                                str(ROOT / "play.py"),
                                "--model",
                                str(model),
                                "--seed",
                                str(secrets.randbelow(2**31)),
                                "--preview",
                                str(demo_dir),
                            ],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
            self.reply(b"{}", "application/json")

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/":
                return self.file(ROOT / "dashboard.html", "text/html; charset=utf-8")
            if route == "/progress":
                config_path = run / "config.json"
                progress_path = run / "progress.jsonl"
                archived = (
                    published_run
                    and not progress_path.is_file()
                    and (results / "training.jsonl").is_file()
                )
                if archived:
                    progress_path = results / "training.jsonl"
                config = (
                    json.loads(config_path.read_text()) if config_path.exists() else {}
                )
                rows = []
                if progress_path.exists():
                    for line in progress_path.read_text().splitlines():
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue  # the current row may still be getting flushed
                data = {
                    "target": rows[-1]["steps"]
                    if archived and rows
                    else config.get("target_steps", config.get("steps", 0)),
                    "finished": archived or (run / "final.zip").exists(),
                    "run": run.name,
                    "history": rows,
                    "updated": progress_path.stat().st_mtime if rows else 0,
                }
                return self.reply(json.dumps(data).encode(), "application/json")
            routes = {
                "/sample": (run / "preview/live.json", "application/json"),
                "/replay": (run / "preview/replay.gif", "image/gif"),
                "/replay-info": (run / "preview/replay.json", "application/json"),
                "/demo-frame": (demo_dir / "live.json", "application/json"),
                "/evaluation": (
                    run / "evaluation-preview/live.json",
                    "application/json",
                ),
            }
            if route in routes:
                path, mime = routes[route]
                if (
                    published_run
                    and not path.exists()
                    and route in ("/replay", "/replay-info")
                ):
                    path = results / (
                        "training-replay.gif"
                        if route == "/replay"
                        else "training-replay.json"
                    )
                return self.file(path, mime)
            self.send_error(404)

        def file(self, path, mime):
            if not path.is_file():
                return self.send_error(404)
            self.reply(path.read_bytes(), mime)

        def reply(self, data, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if demo_process and demo_process.poll() is None:
            demo_process.terminate()
            demo_process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "live-ppo")
    parser.add_argument("--port", type=int, default=8781)
    args = parser.parse_args()
    serve(args.run.resolve(), args.port)
