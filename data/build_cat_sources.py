"""Stream official Open Images metadata, retaining only manifest-listed cats.

Range requests keep memory bounded and permit parallel network reads. CSV bytes
are reassembled in source order before parsing, including quoted multiline text.
Progress snapshots let the image downloader use URLs before this scan finishes.
"""

# INPUT: train_cat.txt and the official CSV containing image URLs and metadata.
# PROCESS: scan the CSV in chunks and keep only the requested training cats.
# OUTPUT: filtered CSV, download-URL JSON, and a report of sources and coverage.

import argparse
import codecs
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


SOURCE_URL = "https://storage.googleapis.com/openimages/v6/oidv6-train-images-with-labels-with-rotation.csv"

# This script builds an address book: image ID -> where to download that image.
# prepare_cats.py uses the address book later to fetch the actual pixels.


# --- Helpers: save complete snapshots and read the large source in chunks ---

def atomic_json(path, value):
    # Publish a complete snapshot in one rename so another process cannot read
    # a half-written JSON file while this metadata scan is still running.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def ranged_lines(url, content_length, etag, chunk_size, workers, progress):
    """Yield physical CSV lines from bounded, ordered concurrent byte ranges."""
    def fetch(start):
        end = min(start + chunk_size, content_length) - 1
        for attempt in range(4):
            try:
                # macOS curl supports HTTP/2; requests/HTTP1 stalls on this large
                # public GCS object in this environment. Never invoke a shell.
                result = subprocess.run([
                    "curl", "--fail", "--silent", "--show-error", "--include",
                    "--connect-timeout", "15", "--max-time", "90",
                    "--range", f"{start}-{end}", "--header", f"If-Match: {etag}", url,
                ], capture_output=True, check=True)
                header, data = result.stdout.split(b"\r\n\r\n", 1)
                expected = f"content-range: bytes {start}-{end}/{content_length}".encode()
                # Check both the requested position and byte count. A successful
                # HTTP response alone does not prove we received the right chunk.
                if expected not in header.lower():
                    raise RuntimeError(f"Server did not honor range at byte {start}")
                if len(data) != end - start + 1:
                    raise RuntimeError(f"Truncated metadata range at byte {start}")
                return data
            except (subprocess.CalledProcessError, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    decoder = codecs.getincrementaldecoder("utf-8")()
    pending_text = ""
    starts = iter(range(0, content_length, chunk_size))
    # Read several network chunks at once, but consume them in original order.
    # Keep unfinished text between chunks: a boundary may cut through a row
    # or even through the bytes of one character.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        queue = []
        for _ in range(workers):
            start = next(starts, None)
            if start is not None:
                queue.append(executor.submit(fetch, start))
        while queue:
            data = queue.pop(0).result()
            start = next(starts, None)
            if start is not None:
                queue.append(executor.submit(fetch, start))
            progress["bytes_read"] += len(data)
            text = pending_text + decoder.decode(data)
            lines = text.split("\n")
            pending_text = lines.pop()
            for line in lines:
                yield line + "\n"
    pending_text += decoder.decode(b"", final=True)
    if pending_text:
        yield pending_text


def main():
    # --- 1. Read settings and the exact image IDs we want ---
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "assets")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mb", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_mb < 1:
        parser.error("workers and chunk-mb must be positive")
    root = args.data_root.resolve()
    manifest_path = root / "train_cat.txt"
    manifest_bytes = manifest_path.read_bytes()
    # The manifest is our shopping list; the large source CSV covers many
    # unrelated images, so retain only IDs on this list.
    desired = set()
    for line in manifest_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        split, image_id = line.strip().split("/")
        if split != "train":
            raise ValueError(f"Unexpected split in train manifest: {line!r}")
        desired.add(image_id.removesuffix(".jpg").lower())

    # --- 2. Read the source's size and version before requesting any chunks ---
    header_text = subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--head",
        "--connect-timeout", "15", "--max-time", "60", SOURCE_URL,
    ]).decode("utf-8")
    headers = dict(line.split(": ", 1) for line in header_text.splitlines() if ": " in line)
    headers = {key.lower(): value for key, value in headers.items()}
    length = int(headers["content-length"])
    etag = headers["etag"]
    # If-Match uses this source version (ETag) for every chunk, preventing a
    # metadata update midway through the scan from mixing different versions.

    # --- 3. Prepare the outputs and progress report ---
    progress = {"bytes_read": 0}
    started = time.monotonic()
    provenance = {
        "source_url": SOURCE_URL,
        "source_content_length": length,
        "source_etag": etag,
        "source_last_modified": headers.get("last-modified"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "requested_count": len(desired),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    urls = {"train": {}}
    csv_partial = root / "train_cat_sources.partial.csv"
    json_path = root / "cat_original_urls.json"
    provenance_path = root / "cat_original_urls.provenance.json"

    def snapshot(status):
        # Provenance records where this address book came from, including a
        # fingerprint of the input manifest, so its coverage can be checked.
        elapsed = time.monotonic() - started
        atomic_json(json_path, urls)
        atomic_json(provenance_path, {
            **provenance,
            "status": status,
            "matched_count": len(urls["train"]),
            "missing_ids": sorted(desired - urls["train"].keys()) if status == "complete" else None,
            "bytes_scanned": progress["bytes_read"],
            "elapsed_seconds": round(elapsed, 2),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(
            f"{status}: {len(urls['train']):,}/{len(desired):,} cats; "
            f"{progress['bytes_read'] / 1e6:.0f}/{length / 1e6:.0f} MB; "
            f"{progress['bytes_read'] / max(elapsed, 0.01) / 1e6:.1f} MB/s",
            flush=True,
        )

    # --- 4. Stream rows, retain matching cats, and publish the final files ---
    print(f"Scanning {length:,} bytes from {SOURCE_URL}", flush=True)
    try:
        lines = ranged_lines(SOURCE_URL, length, etag, args.chunk_mb * 1024 * 1024, args.workers, progress)
        # DictReader assembles complete CSV records, including quoted titles
        # that span several physical lines from ranged_lines().
        reader = csv.DictReader(lines)
        required = {"ImageID", "Subset", "OriginalURL", "OriginalMD5", "Thumbnail300KURL", "Rotation"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected official metadata header: {reader.fieldnames}")
        with csv_partial.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                image_id = row["ImageID"].lower()
                if image_id not in desired:
                    continue
                if row["Subset"] != "train":
                    raise ValueError(f"Official metadata split mismatch for {image_id}")
                # Keep the original checksum and orientation alongside the URL:
                # the downloader needs them to verify and orient original pixels.
                entry = {
                    "original_url": row["OriginalURL"],
                    "thumbnail_url": row["Thumbnail300KURL"],
                    "rotation": row["Rotation"],
                    "original_md5": row["OriginalMD5"],
                    "original_size": row["OriginalSize"],
                }
                if image_id in urls["train"]:
                    if urls["train"][image_id] != entry:
                        raise ValueError(f"Conflicting official metadata for {image_id}")
                    continue
                urls["train"][image_id] = entry
                writer.writerow(row)
                # Periodic snapshots let the downloader begin before every
                # metadata row has been scanned; the filtered CSV stays separate.
                count = len(urls["train"])
                if count == 64 or count % 1000 == 0:
                    handle.flush()
                    snapshot("scanning")
            handle.flush()
        os.replace(csv_partial, root / "train_cat_sources.csv")
        snapshot("complete")
        # Finishing the network scan is not enough: every requested ID must
        # also have a matching source record.
        if desired != urls["train"].keys():
            raise RuntimeError(f"Official metadata missing {len(desired - urls['train'].keys())} cat IDs")
    except Exception:
        snapshot("failed")
        raise


if __name__ == "__main__":
    # Importing the helpers elsewhere does not start this metadata scan.
    main()
