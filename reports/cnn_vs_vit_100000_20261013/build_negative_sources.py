"""Find official download URLs for explicitly human-labeled non-cat images.

The label manifest determines membership. URL metadata only tells us where the
photograph lives; it never supplies or guesses a label. No images are trained
on by this script. The large public CSV is streamed, not retained in memory.
"""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data.build_cat_sources import SOURCE_URL, atomic_json, ranged_lines


def main():
    manifest = ROOT / "data/assets/train_not_cat.txt"
    wanted = {line.split("/")[1].strip() for line in manifest.read_text().splitlines() if line}
    headers_raw = subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--head",
        "--connect-timeout", "15", "--max-time", "60", SOURCE_URL,
    ]).decode()
    headers = {k.lower(): v for k, v in
               (line.split(": ", 1) for line in headers_raw.splitlines() if ": " in line)}
    length, etag = int(headers["content-length"]), headers["etag"]
    progress = {"bytes_read": 0}
    started = time.monotonic()
    urls = {"train": {}}
    url_path = OUT / "not_cat_original_urls.json"

    def snapshot(status):
        atomic_json(url_path, urls)
        atomic_json(OUT / "negative_metadata_status.json", {
            "status": status, "source_url": SOURCE_URL, "source_etag": etag,
            "source_bytes": length, "bytes_scanned": progress["bytes_read"],
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "requested": len(wanted), "matched": len(urls["train"]),
            "seconds": round(time.monotonic() - started, 1),
        })
        print(f"{status}: {len(urls['train']):,}/{len(wanted):,} non-cat URLs; "
              f"{progress['bytes_read']/1e6:.0f}/{length/1e6:.0f} MB", flush=True)

    snapshot("scanning")
    try:
        lines = ranged_lines(SOURCE_URL, length, etag, 8 * 1024**2, 8, progress)
        reader = csv.DictReader(lines)
        for row in reader:
            image_id = row["ImageID"].lower()
            if image_id not in wanted:
                continue
            if row["Subset"] != "train":
                raise ValueError(f"Wrong official split for {image_id}")
            entry = {
                "original_url": row["OriginalURL"], "thumbnail_url": row["Thumbnail300KURL"],
                "rotation": row["Rotation"], "original_md5": row["OriginalMD5"],
                "original_size": row["OriginalSize"],
            }
            if image_id in urls["train"] and urls["train"][image_id] != entry:
                raise ValueError(f"Conflicting metadata for {image_id}")
            urls["train"][image_id] = entry
            if len(urls["train"]) % 25000 == 0:
                snapshot("scanning")
        if urls["train"].keys() != wanted:
            raise ValueError(f"Missing {len(wanted - urls['train'].keys())} metadata entries")
        snapshot("complete")
    except BaseException:
        snapshot("failed")
        raise


if __name__ == "__main__":
    main()
