"""Recover public full-aspect Flickr image URLs through its public oEmbed API.

Defaults to missing training cats without an official Thumbnail300KURL. Pass an
ID list to retry a specific remaining subset. This never changes original Open
Images metadata. Requests are globally limited to four per second; any HTTP429
stops new requests and records Retry-After for a later retry.
"""

# INPUT: filtered official metadata, current downloads, and optional retry IDs.
# PROCESS: ask Flickr for a public image URL and confirm the photo identity.
# OUTPUT: supplemental URL mappings and a separate lookup/failure report.

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import urlencode, urlparse

from data.build_cat_sources import atomic_json

# Recovery finds alternate public addresses for the same photo identities.
# It adds metadata; prepare_cats.py remains responsible for downloading pixels.


def main():
    # --- 1. Read settings and retain the results from earlier attempts ---
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "assets")
    parser.add_argument("--ids", type=Path, help="Optional text file of IDs or train/IDs to look up")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--requests-per-second", type=float, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or not 0 < args.requests_per_second <= 4:
        parser.error("Use 1-4 workers and at most 4 requests per second")
    root = args.data_root.resolve()
    wanted = None
    if args.ids:
        wanted = {line.strip().split("/")[-1].removesuffix(".jpg") for line in args.ids.read_text().splitlines() if line.strip()}
    output = root / "cat_public_urls.json"
    report_path = root / "cat_public_urls.provenance.json"
    if report_path.exists():
        # Preserve the previous attempt's evidence before replacing its report.
        archive = root / "cat_public_url_reports" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
        archive.parent.mkdir(exist_ok=True)
        archive.write_bytes(report_path.read_bytes())
    mappings = json.loads(output.read_text()) if output.exists() else {"train": {}}

    # --- 2. Select photos that still need a public download address ---
    selected = []
    # Avoid repeating work: choose missing photos without a saved recovery URL.
    # By default, focus on photos whose official thumbnail field was empty.
    with (root / "train_cat_sources.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image_id = row["ImageID"]
            if wanted is not None and image_id not in wanted:
                continue
            if wanted is None and row["Thumbnail300KURL"]:
                continue
            if (root / "downloaded_images" / "train" / "cat" / f"{image_id}.jpg").exists():
                continue
            if image_id not in mappings["train"]:
                selected.append(row)

    # --- 3. Coordinate lookup workers and keep their requests rate-limited ---
    stop = threading.Event()
    throttle = threading.Lock()
    # Workers share one throttle, so the rate limit applies to the whole group,
    # not independently to every thread.
    last_request = [0.0]
    rate_limit = []
    failures = {}
    started = time.monotonic()
    processed = 0

    def fetch(row):
        # One lookup: identify the photo, request its metadata, then check that
        # Flickr's returned image still belongs to that exact photo.
        image_id = row["ImageID"]
        # Recheck because the ordinary downloader may fill the file meanwhile.
        if (root / "downloaded_images" / "train" / "cat" / f"{image_id}.jpg").exists():
            return image_id, None, {"status": "already_downloaded"}
        photo_url = row["OriginalLandingURL"]
        photo_match = re.search(r"/photos/[^/]+/(\d+)", photo_url)
        if not photo_match:
            # Four authoritative landing URLs use an old path missing /photos/.
            # Canonicalize explicit NSID/photo ID per Flickr's URL documentation.
            parsed = urlparse(photo_url)
            legacy = re.fullmatch(r"/([0-9]+@N[0-9]+)/(\d+)/?", parsed.path)
            if parsed.hostname in ("flickr.com", "www.flickr.com") and legacy:
                photo_url = f"https://www.flickr.com/photos/{legacy.group(1)}/{legacy.group(2)}/"
                photo_match = re.search(r"/photos/[^/]+/(\d+)", photo_url)
        if not photo_match:
            return image_id, None, {"status": "invalid_photo_url", "photo_url": photo_url}
        endpoint = "https://www.flickr.com/services/oembed/?" + urlencode({
            "format": "json", "url": photo_url, "maxwidth": 640, "maxheight": 640,
        })
        with throttle:
            if stop.is_set():
                return image_id, None, {"status": "deferred_after_rate_limit"}
            time.sleep(max(0, 1 / args.requests_per_second - (time.monotonic() - last_request[0])))
            if stop.is_set():
                return image_id, None, {"status": "deferred_after_rate_limit"}
            last_request[0] = time.monotonic()
        result = subprocess.run([
            "curl", "--silent", "--show-error", "--include", "--connect-timeout", "10", "--max-time", "30", endpoint,
        ], capture_output=True)
        if result.returncode:
            return image_id, None, {"status": "network_error", "detail": result.stderr.decode(errors="replace"), "oembed_url": endpoint}
        header, _, body = result.stdout.partition(b"\r\n\r\n")
        lines = header.decode(errors="replace").splitlines()
        status = int(lines[0].split()[1])
        headers = {k.lower(): v for line in lines[1:] if ": " in line for k, v in [line.split(": ", 1)]}
        evidence = {"status": status, "oembed_url": endpoint, "photo_url": photo_url, "retrieved_at": datetime.now(timezone.utc).isoformat()}
        if status == 429:
            # 429 means the service is rate-limiting us. Stop launching further
            # lookups and save enough context for a later, deliberate retry.
            evidence["retry_after"] = headers.get("retry-after")
            rate_limit.append(evidence)
            stop.set()
        if status != 200:
            return image_id, None, evidence
        try:
            response = json.loads(body)
            # Some Flickr records describe videos; use only their still-image
            # poster URL here. This script never retrieves the video itself.
            source_type = "video_poster" if response.get("type") == "video" else "photo"
            image_url = response.get("thumbnail_url", "") if source_type == "video_poster" else response.get("url", "")
            image_match = re.search(r"/(\d+)_", urlparse(image_url).path)
            page_match = re.search(r"/photos/[^/]+/(\d+)", response.get("web_page", ""))
            original_match = re.search(r"/(\d+)_[^/]+\.jpg(?:\?|$)", row["OriginalURL"])
            host = urlparse(image_url).hostname or ""
            # A working URL is not sufficient: the landing page, official URL,
            # and returned image must refer to the same photo ID. Reject square
            # thumbnail crops because they can remove part of the original scene.
            if (response.get("type") not in ("photo", "video") or not host.endswith(".staticflickr.com")
                    or not image_match or not page_match or not original_match
                    or re.search(r"_[sq]\.jpg(?:\?|$)", image_url)
                    or original_match.group(1) != photo_match.group(1)
                    or image_match.group(1) != photo_match.group(1)
                    or page_match.group(1) != photo_match.group(1)):
                return image_id, None, {**evidence, "status": "no_matching_public_photo", "response": response}
            return image_id, {
                "url": image_url,
                "thumbnail_url": image_url,
                "photo_url": photo_url,
                "original_landing_url": row["OriginalLandingURL"],
                "oembed_url": endpoint,
                "source": "flickr_oembed",
                "source_type": source_type,
                "metadata_source": "flickr_oembed",
                "retrieved_at": evidence["retrieved_at"],
                "width": response.get("thumbnail_width") if source_type == "video_poster" else response.get("width"),
                "height": response.get("thumbnail_height") if source_type == "video_poster" else response.get("height"),
                "identity_assertion": {"flickr_photo_id": photo_match.group(1), "official_original_url": row["OriginalURL"], "original_landing_and_response_ids_match": True},
                "response": response,
            }, None
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            return image_id, None, {**evidence, "status": "invalid_response", "detail": str(error)}

    # --- 4. Save usable URLs separately from diagnostic bookkeeping ---
    def snapshot(status):
        # Keep recovered URLs and the record of failures as separate outputs.
        # This does not rewrite the official Open Images metadata.
        atomic_json(output, mappings)
        atomic_json(report_path, {
            "status": status,
            "source": "Flickr public oEmbed API",
            "official_url_documentation": "https://www.flickr.com/services/api/misc.urls.html",
            "oembed_specification": "https://oembed.com/",
            "selection": str(args.ids) if args.ids else "missing cats without official Thumbnail300KURL",
            "requested_this_run": len(selected),
            "processed_this_run": processed,
            "recovered_total": len(mappings["train"]),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "requests_per_second_limit": args.requests_per_second,
            "workers": args.workers,
            "rate_limit_responses": rate_limit,
            "failures": failures,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(f"{status}: processed {processed}/{len(selected)}; recovered total {len(mappings['train'])}; failures {len(failures)}", flush=True)

    # --- 5. Run the selected lookups and periodically save progress ---
    snapshot("running")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(fetch, row) for row in selected]
        for future in as_completed(futures):
            image_id, entry, error = future.result()
            processed += 1
            if entry:
                mappings["train"][image_id] = entry
            elif error:
                # Includes failed and deferred lookups; their absence from the
                # mapping must not be mistaken for a successfully recovered URL.
                failures[image_id] = error
            if processed % 100 == 0:
                snapshot("rate_limited" if stop.is_set() else "running")
    snapshot("rate_limited" if stop.is_set() else "complete")
    if stop.is_set():
        raise SystemExit("Flickr returned HTTP429; no new requests were sent after detection. Honor the recorded Retry-After before retrying.")


if __name__ == "__main__":
    # Network lookups start only when this script is run directly.
    main()
