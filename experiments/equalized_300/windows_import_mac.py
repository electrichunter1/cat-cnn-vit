"""Copy acknowledged Mac run outputs over the existing private Ethernet link."""

import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import tempfile

from .data import read, save, sha
from .windows_audit_fresh import assignments, source_parity

HOST = "10.10.10.2"
PORT = 8766
PEER = "10.10.10.1"
METADATA_LIMIT = 2 * 1024 * 1024
ARTIFACT_LIMIT = 160 * 1024 * 1024
FIXED = {"history.json", "last-ack.json", "best.pt", "last.pt"}


def connection():
    return HTTPConnection(HOST, PORT, timeout=40, source_address=(PEER, 0))


def get_metadata(path):
    conn = connection()
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        if reply.status != 200:
            raise OSError(f"Direct-link GET {path}: HTTP {reply.status}")
        length = int(reply.getheader("Content-Length"))
        if not 0 < length <= METADATA_LIMIT:
            raise ValueError("Unexpected metadata length")
        body = reply.read(length)
        if len(body) != length:
            raise OSError(f"Truncated metadata: {path}")
        return body, json.loads(body)
    finally:
        conn.close()


def get_artifact(url, output, wanted):
    conn = connection()
    try:
        conn.request("GET", url)
        receipt = conn.getresponse()
        if receipt.status != 200:
            raise OSError(f"Direct-link GET {url}: HTTP {receipt.status}")
        length = int(receipt.getheader("Content-Length"))
        if not 0 < length <= ARTIFACT_LIMIT:
            raise ValueError(f"Invalid artifact length: {url}")
        digest = sha256()
        bytes_read = 0
        with output.open("xb") as stream:
            while block := receipt.read(1024 * 1024):
                stream.write(block)
                digest.update(block)
                bytes_read += len(block)
        if bytes_read != length or digest.hexdigest() != wanted:
            raise ValueError(f"Transferred artifact failed its SHA or byte count: {url}")
    finally:
        conn.close()


def acquire(ownership_path, destination):
    ownership = read(ownership_path)
    sources = source_parity(ownership)
    expected = {cfg["name"]: cfg for cfg in assignments(ownership, "mac")}
    ownership_hash = sha(ownership_path)
    status_bytes, status = get_metadata("/status.json")
    if set(status["assigned_runs"]) != set(expected) or not set(status["complete_runs"]) <= set(expected):
        raise ValueError("Live Mac queue differs from committed assignments")
    destination.mkdir(parents=True, exist_ok=True)
    out = destination / "runs"
    out.mkdir(exist_ok=True)
    existing = []
    for run in status["complete_runs"]:
        folder = out / run
        url = f"/runs/{run}"
        if folder.exists():
            result_bytes = (folder / "result.json").read_bytes()
            result = json.loads(result_bytes)
        else:
            result_bytes, result = get_metadata(f"{url}/result.json")
        metadata = result["inputs"]
        if (result["complete"] is not True or result["trained_epochs"] != 300
                or result["config"] != expected[run] or metadata["config"] != expected[run]
                or metadata["sources"] != sources or metadata["ownership_sha256"] != ownership_hash
                or metadata["environment"]["device"] != "mps"):
            raise ValueError(f"Incomplete or unbound Mac result: {run}")
        files = result["files_sha256"]
        if len(files) != 49 or any(
                (file not in FIXED and not re.fullmatch(r"(?:predictions-e\d{4}\.npz|model-e\d{4}\.pt)", file))
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                for file, digest in files.items()):
            raise ValueError(f"Invalid artifact list: {run}")
        if not folder.exists():
            stage = Path(tempfile.mkdtemp(prefix=".mac-transfer-", dir=out))
            _, actual_inputs = get_metadata(f"{url}/inputs.json")
            if actual_inputs != metadata:
                raise ValueError(f"Changed Mac input binding: {run}")
            for name, digest in files.items():
                get_artifact(f"{url}/{name}", stage / name, digest)
            save(stage / "inputs.json", actual_inputs)
            (stage / "result.json").write_bytes(result_bytes)
            stage.rename(folder)
        elif any(sha(folder / name) != digest for name, digest in files.items()):
            raise ValueError(f"An imported Mac artifact changed: {run}")
        existing.append({"run": run, "result_sha256": sha(folder / "result.json")})
    receipt = {
        "host": HOST, "ownership_sha256": ownership_hash, "queue_observation": status,
        "queue_observation_sha256": sha256(status_bytes).hexdigest(), "imported": existing,
    }
    save(destination / "mac-import-observation.json", receipt)
    if status["queue_complete"] and set(status["complete_runs"]) == set(expected):
        save(destination / "mac-queue-complete.json",
             {"complete": True, "ownership_sha256": ownership_hash, "runs": sorted(expected),
              "basis": "Direct-link Mac queue completion and checked full artifact transfer",
              "observation_sha256": sha(destination / "mac-import-observation.json")})
    summary = {"imported": len(existing), "assigned": len(expected), "complete": status["queue_complete"],
               "active_run": (status["active"] or {}).get("run"), "epoch": (status["active"] or {}).get("epoch")}
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ownership", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    acquire(args.ownership, args.output)
