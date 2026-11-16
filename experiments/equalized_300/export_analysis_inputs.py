"""Publish compact Mac prediction evidence when the direct cable is unavailable."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from .analyze import require
from .data import read, save, sha
from .mac_finish import publish
from .worker import ROOT, source_hashes


def copy_run(source, destination, ownership_digest):
    result = read(source / "result.json")
    inputs = read(source / "inputs.json")
    require(result["complete"] and result["trained_epochs"] == 300
            and result["inputs"] == inputs and inputs["sources"] == source_hashes()
            and inputs["ownership_sha256"] == ownership_digest
            and inputs["environment"]["device"] == "mps", "Unbound Mac result")
    files = ["result.json", "inputs.json", "history.json", "last-ack.json"]
    files += [look["prediction_path"] for look in result["looks"]]
    require(len(files) == len(set(files)) == 44, "Expected forty prediction sets and four metadata files")
    destination.mkdir(parents=True)
    for filename in files:
        path = source / filename
        if filename in result["files_sha256"]:
            require(sha(path) == result["files_sha256"][filename], f"Changed artifact {path}")
        shutil.copyfile(path, destination / filename)
        require(sha(path) == sha(destination / filename), "Export copy changed bytes")
    return {"run": source.name, "result_sha256": sha(destination / "result.json"),
            "files_sha256": {name: sha(destination / name) for name in files}}


def run(args):
    work = args.work.resolve()
    state = work / "mac-analysis-export-state.json"
    queue_path = work / "mac-queue-complete.json"
    save(state, {"phase": "waiting_for_quality", "quality_pid": args.quality_pid})
    while not queue_path.exists():
        try:
            os.kill(args.quality_pid, 0)
        except ProcessLookupError:
            require(queue_path.exists(), "Mac worker exited before queue completion")
            break
        time.sleep(15)
    ownership_path = ROOT / "experiments/equalized_300/ownership.json"
    ownership, queue = read(ownership_path), read(queue_path)
    digest = sha(ownership_path)
    expected = {name for name, host in ownership["runs"].items() if host == "mac"}
    require(queue["complete"] and set(queue["runs"]) == expected
            and queue["ownership_sha256"] == digest, "Mac queue is incomplete")
    destination = ROOT / "reports/equalized_300_20261115/mac-analysis-inputs"
    if destination.exists():
        receipt = read(destination / "export-receipt.json")
        require(receipt["complete"] and {r["run"] for r in receipt["runs"]} == expected,
                "Existing analysis export is incomplete")
        for row in receipt["runs"]:
            for name, wanted in row["files_sha256"].items():
                require(sha(destination / "runs" / row["run"] / name) == wanted, "Existing export changed")
    else:
        save(state, {"phase": "copying_prediction_evidence"})
        stage = Path(tempfile.mkdtemp(prefix=".mac-analysis-inputs-", dir=destination.parent))
        rows = [copy_run(work / "runs" / name, stage / "runs" / name, digest) for name in sorted(expected)]
        shutil.copyfile(queue_path, stage / queue_path.name)
        save(stage / "export-receipt.json", {
            "complete": True, "scope": "CPU analysis inputs for all eleven Mac runs",
            "transfer": "Authenticated private Git repository after loss of direct Ethernet carrier",
            "ownership_sha256": digest, "source_sha256": source_hashes(),
            "queue_sha256": sha(stage / queue_path.name), "runs": rows,
            "checkpoint_verification": "Actual checkpoints remain on Mac for native MPS replay and explanation receipts"})
        stage.rename(destination)
    save(state, {"phase": "publishing_prediction_evidence"})
    publisher_work = work / "analysis-export-publication"
    publisher_work.mkdir(exist_ok=True)
    commit = publish([destination.relative_to(ROOT).as_posix()], publisher_work,
                     message="Publish complete Mac prediction evidence for combined CPU analysis")
    save(state, {"phase": "published", "commit": commit, "runs": len(expected),
                 "path": destination.relative_to(ROOT).as_posix()})
    print(json.dumps({"published": True, "commit": commit, "runs": len(expected)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--quality-pid", type=int, required=True)
    run(parser.parse_args())
