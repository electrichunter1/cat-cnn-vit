"""Continue approved data preparation when the verified original download finishes.

Never starts or approves training. Source changes invalidate this queued job.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.imagenet_fullframe_source import DEFAULT_DATA, DATASET, REVISION
from training.imagenet_scale import keep_windows_awake


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=int, default=15)
    args = parser.parse_args()
    if args.poll_seconds < 5: parser.error("Poll interval must be >=5 seconds")
    watched = ["data/full_frame.py", "data/cat_data.py", "data/imagenet_fullframe.py",
               "data/imagenet_fullframe_source.py", "data/imagenet128.py", "models/execution.py",
               "scripts/prepare_fullframe_imagenet.py"]
    expected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in watched}
    state_path = ROOT / "work/fullframe-auto-prepare-state.json"
    def state(stage, **extra):
        value = {"stage": stage, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                 "dataset": DATASET, "revision": REVISION, "watched_source_sha256": expected,
                 "training_started": False, **extra}
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)
    state("waiting_for_verified_original_download")
    print("Waiting for completed pinned original download; data preparation queued, quality training remains gated", flush=True)
    with keep_windows_awake():
        while True:
            provenance_path = DEFAULT_DATA / "download-provenance.json"
            try:
                provenance = json.loads(provenance_path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                provenance = {}
            if provenance.get("completed_at_utc"):
                if provenance.get("dataset") != DATASET or provenance.get("revision") != REVISION:
                    state("stopped_source_provenance_changed")
                    raise ValueError("Downloaded source pin differs")
                break
            time.sleep(args.poll_seconds)
        actual = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in watched}
        if actual != expected:
            state("stopped_preparation_code_changed")
            raise ValueError("Queued data/preprocessing code changed; review and restart the preparation job")
        state("decoding_hashing_and_freezing_originals")
        print("All original source downloads verified; starting full-frame decode/hash/identity/freeze", flush=True)
        with (ROOT / "work/fullframe-complete-cache.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run([sys.executable, "scripts/prepare_fullframe_imagenet.py"], cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            state("preparation_failed", exit_code=completed.returncode)
            raise RuntimeError("Full-frame preparation failed; inspect the local preparation log")
        state("original_cache_and_unapproved_frozen_protocol_ready")
        print("Full-frame cache and frozen candidate memberships ready. No quality training started; coordinator review is still required", flush=True)


if __name__ == "__main__":
    main()
