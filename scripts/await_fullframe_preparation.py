"""Continue reviewed data preparation, optionally alongside verified downloads.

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
from data.imagenet_fullframe import PREPARATION_SOURCES
from training.imagenet_scale import keep_windows_awake


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--overlap-download", action="store_true",
                        help="Prepare each verified source shard while later downloads continue")
    args = parser.parse_args()
    if args.poll_seconds < 5: parser.error("Poll interval must be >=5 seconds")
    watched = [*PREPARATION_SOURCES, "scripts/await_fullframe_preparation.py",
               "training/imagenet_scale.py",
               "data/external/imagenet_fullframe/source-tree.json",
               "reports/imagenet128_scale_20261028/approved-protocol.json",
               "data/external/imagenet128/cache/frozen-indices.npz"]
    expected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in watched}
    state_path = ROOT / "work/fullframe-auto-prepare-state.json"
    def state(stage, **extra):
        value = {"stage": stage, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                 "dataset": DATASET, "revision": REVISION, "watched_critical_input_sha256": expected,
                 "overlap_download": args.overlap_download,
                 "training_started": False, **extra}
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)
    def assert_unchanged():
        actual = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in watched}
        if actual != expected:
            state("stopped_preparation_input_changed")
            raise ValueError("Queued preparation code, pinned manifest or historical membership inputs changed; review and restart")

    state("starting_verified_shard_overlap" if args.overlap_download else "waiting_for_verified_original_download")
    print("Data preparation queued; quality training remains gated", flush=True)
    with keep_windows_awake():
        while not args.overlap_download:
            assert_unchanged()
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
        assert_unchanged()
        state("decoding_hashing_and_freezing_originals")
        print("Preparing verified original shards; full-corpus gates remain before final publication", flush=True)
        command = [sys.executable, "scripts/prepare_fullframe_imagenet.py"]
        if args.overlap_download:
            command.append("--overlap-download")
        with (ROOT / "work/fullframe-complete-cache.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    assert_unchanged()
                    time.sleep(args.poll_seconds)
                assert_unchanged()
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
        if child.returncode:
            state("preparation_failed", exit_code=child.returncode)
            raise RuntimeError("Full-frame preparation failed; inspect the local preparation log")
        state("original_cache_and_unapproved_frozen_protocol_ready")
        print("Full-frame cache and frozen candidate memberships ready. No quality training started; coordinator review is still required", flush=True)


if __name__ == "__main__":
    main()
