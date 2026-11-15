"""Temporary read-only direct-link transfer of the five verified cache files."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

FILES = frozenset(("images.npy", "raw_ids.npy", "source_labels.npy", "folds.npz", "receipt.json"))
BIND_IP = "10.10.10.1"
MAC_IP = "10.10.10.2"
PORT = 8765


class CacheTransfer(ThreadingHTTPServer):
    def __init__(self, root):
        self.files = {name: root / name for name in FILES}
        for name, path in self.files.items():
            if not path.is_file() or path.resolve() != root / name:
                raise ValueError(f"Invalid export file: {name}")
        receipt = json.loads(self.files["receipt.json"].read_text(encoding="utf-8"))
        if receipt["complete"] is not True or set(receipt["files"]) != FILES - {"receipt.json"}:
            raise ValueError("Export has no complete receipt")
        for name, expected in receipt["files"].items():
            if self.files[name].stat().st_size != expected["bytes"]:
                raise ValueError(f"Export size changed: {name}")
        self.completed = set()
        self.lock = threading.Lock()
        super().__init__((BIND_IP, PORT), CacheRequest)
        self.timeout = 1

    def verify_request(self, request, address):
        return address[0] == MAC_IP


class CacheRequest(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(60)
        super().setup()

    def serve(self, send_body):
        if self.path not in {f"/{name}" for name in FILES}:
            self.send_error(404)
            return
        name = self.path[1:]
        path = self.server.files[name]
        with path.open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not send_body:
                return
            try:
                while chunk := stream.read(1024 * 1024):
                    self.wfile.write(chunk)
                self.wfile.flush()
            except OSError as error:
                print(f"incomplete {name}: {error}", flush=True)
                return
        with self.server.lock:
            self.server.completed.add(name)
        print(f"served {name}", flush=True)

    def do_GET(self):
        self.serve(send_body=True)

    def do_HEAD(self):
        self.serve(send_body=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    deadline = time.monotonic() + 120 * 60
    with CacheTransfer(args.directory.resolve()) as server:
        print(f"ready {BIND_IP}:{PORT} peer={MAC_IP}", flush=True)
        while time.monotonic() < deadline:
            server.handle_request()
            with server.lock:
                if server.completed == FILES:
                    print("served all five files; stopping", flush=True)
                    break
        else:
            print("transfer window expired", flush=True)
