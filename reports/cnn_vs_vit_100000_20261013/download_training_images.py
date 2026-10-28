"""Download additional verified training examples without touching evaluation.

This reuses the project's source-identity, JPEG decoding, atomic file writes,
disk-space guard, and shared HTTP 429 cooldown. Each attempt is logged, including
unavailable photos; a URL or a label row is never counted as a downloaded image.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import random
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import data.prepare_cats as downloader
from data.build_cat_sources import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("cat", "not_cat"), required=True)
    parser.add_argument("--target", type=int, default=50300)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-attempts", type=int, default=0)
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    assets = ROOT / "data/assets"
    metadata_file = (assets / "cat_original_urls.json" if args.label == "cat"
                     else OUT / "not_cat_original_urls.json")
    metadata = json.loads(metadata_file.read_text())["train"]
    expected = {line.split("/")[1].strip() for line in
                (assets / f"train_{args.label}.txt").read_text().splitlines() if line}
    folder = assets / "downloaded_images/train" / args.label
    present = {p.stem for p in folder.glob("*.jpg")} & expected
    candidates = sorted(expected - present)
    random.Random(f"42:download:{args.label}").shuffle(candidates)
    if args.max_attempts:
        candidates = candidates[:args.max_attempts]
    if any(i not in metadata for i in candidates):
        raise RuntimeError("Wait for the official URL metadata scan to complete")
    downloader.PROVENANCE_PATH = OUT / f"{args.label}_new_downloads.jsonl"
    start = time.monotonic()
    counts = {"initial": len(present), "attempted": 0, "successful": 0, "failed": 0}

    def interrupt(signum, frame):
        downloader.STOP.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)

    def snapshot(state):
        value = {**counts, "label": args.label, "target": args.target, "state": state,
                 "current": counts["initial"] + counts["successful"],
                 "seconds": round(time.monotonic() - start, 1)}
        atomic_json(OUT / f"{args.label}_download_status.json", value)
        print(json.dumps(value), flush=True)

    def fetch(image_id):
        entry = metadata[image_id]
        if args.original_only:
            entry = {k: v for k, v in entry.items() if k != "thumbnail_url"}
        return downloader.download_image("train", image_id, folder / f"{image_id}.jpg",
                                         1, 20, metadata=entry,
                                         thumbnail_only=not args.original_only)

    snapshot("downloading")
    try:
        with (OUT / f"{args.label}_download_attempts.jsonl").open("a") as audit:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                # Keep only a few transfers in flight. Refill as each finishes,
                # so one unavailable URL cannot idle every other download worker.
                remaining = iter(candidates)
                pending = set()
                exhausted = False
                while True:
                    needed = args.target - counts["initial"] - counts["successful"]
                    while not exhausted and len(pending) < min(args.workers, needed):
                        image_id = next(remaining, None)
                        if image_id is None:
                            exhausted = True
                        else:
                            pending.add(pool.submit(fetch, image_id))
                    if not pending:
                        break
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        result = future.result()
                        counts["attempted"] += 1
                        counts["successful" if result["success"] else "failed"] += 1
                        audit.write(json.dumps(result) + "\n")
                        if counts["attempted"] % 500 == 0:
                            audit.flush()
                            snapshot("downloading")
        reached = counts["initial"] + counts["successful"] >= args.target
        snapshot("target_reached" if reached else "candidate_limit_reached")
    except BaseException:
        downloader.STOP.set()
        snapshot("interrupted_or_failed")
        raise


if __name__ == "__main__":
    main()
