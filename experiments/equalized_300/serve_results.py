"""Read-only, direct-link export of completed Mac run artifacts to BuzzPC."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import time
from urllib.parse import unquote, urlsplit

from .data import read


def allowed_artifact(output, run_names, request_path):
    path = unquote(urlsplit(request_path).path)
    parts = path.strip("/").split("/")
    if len(parts) != 3 or parts[0] != "runs" or parts[1] not in run_names:
        return None
    fixed = {"result.json", "inputs.json", "history.json", "last-ack.json", "best.pt", "last.pt"}
    filename = parts[2]
    if filename not in fixed and not re.fullmatch(r"(?:predictions-e\d{4}\.npz|model-e\d{4}\.pt)", filename):
        return None
    folder = Path(output) / "runs" / parts[1]
    # Mutable weights are exported only after the run is complete and its result
    # binds their hashes. A partial run never becomes a heatmap input.
    if not (folder / "result.json").is_file():
        return None
    artifact = folder / filename
    if not artifact.is_file() or not artifact.resolve().is_relative_to(folder.resolve()):
        return None
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ownership", type=Path, required=True)
    parser.add_argument("--bind", default="10.10.10.2")
    parser.add_argument("--peer", default="10.10.10.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--max-hours", type=float, default=48.)
    args = parser.parse_args()
    if args.bind != "10.10.10.2" or args.peer != "10.10.10.1":
        parser.error("This export is restricted to the existing Mac/BuzzPC direct link")
    ownership = read(args.ownership)
    run_names = {k for k, v in ownership["runs"].items() if v == "mac"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.client_address[0] != args.peer:
                self.send_error(403)
                return
            if urlsplit(self.path).path == "/status.json":
                state = args.output / "mac-active-status.json"
                complete = [name for name in sorted(run_names)
                            if (args.output / "runs" / name / "result.json").is_file()]
                payload = json.dumps({"active": read(state) if state.exists() else None,
                                      "complete_runs": complete, "assigned_runs": sorted(run_names),
                                      "queue_complete": (args.output / "mac-queue-complete.json").exists()}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            path = allowed_artifact(args.output, run_names, self.path)
            if path is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            try:
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                        self.wfile.write(block)
            except (ConnectionResetError, BrokenPipeError):
                pass

        def log_message(self, message, *values):
            print(self.client_address[0], message % values, flush=True)

    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.timeout = 1.
    deadline = time.monotonic() + args.max_hours * 3600
    try:
        while time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
