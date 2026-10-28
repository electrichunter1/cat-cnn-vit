#!/usr/bin/env python3
"""Download and fully decode every human-verified Open Images cat image.

Uses official Flickr source metadata and the same public CVDF S3 bucket as
Open Images' official downloader (CVDF mirrors only the densely labeled subset):
https://storage.googleapis.com/openimages/web/download_v7.html
Existing valid images are retained; replacements become visible only after
download and Pillow decoding succeed. Rerunning safely resumes partial work.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

from PIL import Image, ImageFile, ImageOps


# DATA PREPARATION — where this file fits
# INPUT: *_cat.txt lists of expected IDs, official annotation CSVs, and URL JSON.
# PROCESS: check the lists -> decode existing files -> download missing/corrupt
#          files -> validate downloaded pixels -> save images and an audit report.
# OUTPUT: downloaded_images/<split>/cat/<image_id>.jpg, a JSON status report,
#         and cat_download_provenance.jsonl (one successful download per line).
# Start reading at main() for the overall workflow; the helpers below implement
# its individual steps. This script prepares cat images; train.py learns weights.

# 1. CONFIGURATION AND SHARED WORKER STATE
# A thread is a worker inside this process. Locks protect shared information;
# STOP is a signal that every worker can check before doing more work.
ROOT = Path(__file__).resolve().parent / "assets"
# Preparation connects three things: an expected image ID, a source URL,
# and a verified local JPG. Model training reads those JPGs separately.
CAT_LABEL = "/m/01yrx"
ANNOTATIONS = {
    "train": "oidv7-train-annotations-human-imagelabels.csv",
    "validation": "oidv7-val-annotations-human-imagelabels.csv",
    "test": "oidv7-test-annotations-human-imagelabels.csv",
}
BASE_URL = "https://open-images-dataset.s3.amazonaws.com"
STOP = threading.Event()
# Shared coordination lets workers stop together, respect service cooldowns,
# and append provenance without interleaving their records.
METADATA_LOCK = threading.Lock()
SOURCE_METADATA: dict = {}
SOURCE_METADATA_PATH: Path | None = None
METADATA_REFRESHED = 0.0
COOLDOWN_LOCK = threading.Lock()
COOLDOWN_UNTIL = 0.0
PROVENANCE_LOCK = threading.Lock()
PROVENANCE_PATH: Path | None = None
ImageFile.LOAD_TRUNCATED_IMAGES = False


# 2. CHECK THE EXPECTED DATA AND THE FILES ALREADY ON DISK
# A manifest is a list of expected image IDs, not a folder of image pixels.
def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    # Write a temporary file, then rename it: readers see the old complete
    # report or the new complete report, never a partially written report.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def read_manifest(split: str, labels_dir: Path) -> list[str]:
    # Example entry: train/0123456789abcdef. Keep only the ID after checking
    # both its format and its split, so paths cannot silently mix datasets.
    path = labels_dir / f"{split}_cat.txt"
    identifiers = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        match = re.fullmatch(rf"{split}/([a-fA-F0-9]{{16}})", line.strip())
        if not match:
            raise ValueError(f"Invalid entry in {path}:{line_number}: {line!r}")
        identifiers.append(match[1].lower())
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"Duplicate image IDs in {path}")
    return identifiers


def verify_annotation_manifest(split: str, labels_dir: Path, identifiers: list[str]) -> dict:
    """Stream large CSVs, parsing only rows containing the exact cat label."""
    source = labels_dir / ANNOTATIONS[split]
    positives: set[str] = set()
    positive_rows = 0
    with source.open(newline="", encoding="utf-8") as handle:
        columns = next(csv.reader(handle))
        indices = {name: columns.index(name) for name in ("ImageID", "LabelName", "Confidence")}
        for line in handle:
            if CAT_LABEL not in line:
                continue
            row = next(csv.reader([line]))
            # Confidence=1 is the annotation's positive cat label. It is not
            # a probability produced by our model; no model runs in this file.
            if row[indices["LabelName"]] == CAT_LABEL and float(row[indices["Confidence"]]) == 1:
                positives.add(row[indices["ImageID"]].lower())
                positive_rows += 1
    supplied = set(identifiers)
    # A manifest must match the positive annotations, not merely look like a
    # plausible list of filenames. This detects omitted or extra cat IDs.
    missing, extra = sorted(positives - supplied), sorted(supplied - positives)
    if missing or extra:
        raise ValueError(
            f"{split} manifest differs from source: {len(missing)} missing and {len(extra)} extra IDs. "
            "Regenerate with python -m data.dataset_picker, then rerun."
        )
    return {
        "verified_against": str(source),
        "annotation_positive_rows": positive_rows,
        "annotation_unique_positive_ids": len(positives),
        "manifest_sha256": hashlib.sha256((labels_dir / f"{split}_cat.txt").read_bytes()).hexdigest(),
        "matches_annotations": True,
    }


def validate_image(path: Path, require_jpeg: bool = False) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, "missing"
    try:
        with Image.open(path) as im:
            if require_jpeg and im.format not in {"JPEG", "MPO"}:
                raise ValueError(f"Expected a JPEG photo, received {im.format}")
            im.verify()
        # Pillow requires reopening after verify() before reading the pixels.
        with Image.open(path) as im:
            im.load()
            im.convert("RGB").load()
        # verify() checks structure; load() also forces pixel decoding. Neither
        # operation independently checks whether the photograph contains a cat.
        return True, None
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


# 3. FIND A SOURCE AND TRANSFER ITS BYTES
# URL metadata is an address book: split -> image ID -> possible source URLs.
# A working URL is only the first check; download_image() validates its contents.
def current_flickr_url(url: str) -> str:
    """Use Flickr's documented current CDN syntax with identical photo secrets.

    https://www.flickr.com/services/api/misc.urls.html
    """
    parsed = urlparse(url)
    match = re.fullmatch(r"/(?:[0-9]+/)?([0-9]+)/([^/]+)", parsed.path)
    if (parsed.hostname or "").endswith(".staticflickr.com") and match:
        return f"https://live.staticflickr.com/{match[1]}/{match[2]}"
    return url.replace("http://", "https://", 1)


class DownloadError(OSError):
    # Keep the HTTP status and retry decision alongside the error message.
    # "permanent" stops retries of this candidate, not all alternative sources.
    def __init__(self, message: str, status: int | None = None, permanent: bool = False):
        super().__init__(message)
        self.status = status
        self.permanent = permanent


def wait_for_metadata(split: str, image_id: str) -> dict:
    """Follow atomic metadata snapshots while their acquisition is running."""
    global SOURCE_METADATA, METADATA_REFRESHED
    if SOURCE_METADATA_PATH is None:
        return {}
    while not STOP.is_set():
        with METADATA_LOCK:
            # Metadata acquisition may be running separately. Reload its complete
            # snapshots periodically instead of making each worker reread at once.
            if time.monotonic() - METADATA_REFRESHED > 3:
                SOURCE_METADATA = json.loads(SOURCE_METADATA_PATH.read_text())
                METADATA_REFRESHED = time.monotonic()
            entry = SOURCE_METADATA.get(split, {}).get(image_id)
            if entry:
                return entry
            provenance_path = SOURCE_METADATA_PATH.with_suffix(".provenance.json")
            status = json.loads(provenance_path.read_text()).get("status") if provenance_path.is_file() else "unknown"
            if status not in {"running", "scanning"}:
                return {}
        STOP.wait(2)
    return {}


def fetch_url(url: str, destination: Path, timeout: float) -> dict:
    """Use curl's bounded transport; Python HTTPS was abnormally slow here."""
    global COOLDOWN_UNTIL
    while not STOP.is_set():
        with COOLDOWN_LOCK:
            wait = COOLDOWN_UNTIL - time.monotonic()
        if wait <= 0:
            break
        STOP.wait(min(wait, 1))
    if STOP.is_set():
        raise DownloadError("Interrupted")
    header_file = destination.with_suffix(".headers.part")
    try:
        # curl writes image bytes to destination and transfer statistics to
        # stdout. Explicit time and size limits keep one bad URL from hanging.
        result = subprocess.run(
            ["curl", "--silent", "--show-error", "--location", "--connect-timeout", "10",
             "--max-time", str(timeout), "--max-filesize", str(256 * 1024 ** 2),
             "--output", str(destination), "--dump-header", str(header_file), "--write-out", "%{json}", url],
            capture_output=True, text=True, timeout=timeout + 5,
        )
    except subprocess.TimeoutExpired as exc:
        raise DownloadError(f"curl timed out after {timeout + 5}s") from exc
    finally:
        headers = header_file.read_text(errors="replace") if header_file.is_file() else ""
        header_file.unlink(missing_ok=True)
    info = json.loads(result.stdout) if result.stdout.strip().startswith("{") else {}
    status = info.get("http_code")
    if status == 429:
        # HTTP 429 asks clients to slow down. All threads share this cooldown,
        # including Retry-After when the service supplies it.
        retry_after = 30.0
        for line in headers.splitlines():
            if line.lower().startswith("retry-after:"):
                value = line.split(":", 1)[1].strip()
                try:
                    retry_after = max(1.0, float(value))
                except ValueError:
                    try:
                        retry_after = max(1.0, parsedate_to_datetime(value).timestamp() - time.time())
                    except (ValueError, TypeError):
                        pass
        with COOLDOWN_LOCK:
            first = COOLDOWN_UNTIL <= time.monotonic()
            COOLDOWN_UNTIL = max(COOLDOWN_UNTIL, time.monotonic() + retry_after)
        if first:
            print(f"Source HTTP429: all downloads cooling down for {retry_after:g}s", flush=True)
    if result.returncode or status != 200:
        raise DownloadError(f"HTTP {status}; curl exit {result.returncode}: {result.stderr.strip()}", status)
    effective = info.get("url_effective", url).lower()
    if "photo_unavailable" in effective or "image_unavailable" in effective:
        raise DownloadError("Source redirected to an unavailable-image placeholder", status, permanent=True)
    return {"bytes": destination.stat().st_size, "effective_url": info.get("url_effective", url)}


# 4. PREPARE ONE IMAGE — this is the job given to each download worker
# INPUT: one split/ID, its destination, and possible URLs.
# OUTPUT: a success/failure dictionary; only validated bytes become a final JPG.
def download_image(
    split: str, image_id: str, destination: Path, retries: int, timeout: float,
    metadata: dict | None = None, max_side: int = 1024, thumbnail_only: bool = False,
) -> dict:
    """Try official metadata thumbnails/originals, then CVDF's dense subset.

    Flickr thumbnails already have their author's intended orientation. Only
    original pixels need the metadata's counterclockwise rotation applied.
    """
    metadata = metadata or wait_for_metadata(split, image_id)
    candidates = []
    # Try available renditions of the same identity. Thumbnail-only mode
    # postpones originals and the mirror instead of treating them as exhausted.
    for name, field in (("thumbnail", "thumbnail_url"), ("original", "original_url")):
        if thumbnail_only and name == "original":
            continue
        url = metadata.get(field)
        if url and url != "nan":
            candidates.append((name, current_flickr_url(url), url))
            if name == "thumbnail":
                for suffix in ("n", "m", "t"):
                    smaller = re.sub(r"(?:_[a-z])?\.jpg$", f"_{suffix}.jpg", current_flickr_url(url))
                    if smaller != current_flickr_url(url):
                        candidates.append((f"thumbnail_{suffix}", smaller, url))
    mirror_url = f"{BASE_URL}/{split}/{image_id}.jpg"
    if not thumbnail_only:
        candidates.append(("cvdf", mirror_url, mirror_url))
    partial = destination.with_suffix(".jpg.part")
    # Keep unfinished downloads out of the final image folder's *.jpg listing.
    # A file becomes a usable sample only after source and decode checks pass.
    source_errors = []
    # The outer loop switches sources. The inner loop retries one source when
    # its failure might be temporary; each source has its own retry budget.
    for source, url, metadata_url in candidates:
        last_error, status_code = "not attempted", None
        for attempt in range(1, retries + 1):
            if STOP.is_set():
                return {"success": False, "split": split, "image_id": image_id, "unavailable": False, "error": "interrupted"}
            try:
                if shutil.disk_usage(destination.parent).free < 10 * 1024 ** 3:
                    STOP.set()
                    raise OSError("Stopped downloads to preserve 10 GiB free disk space")
                status_code = None
                transfer = fetch_url(url, partial, timeout)
                status_code, size = 200, transfer["bytes"]
                md5_verified = False
                if source == "original":
                    expected_md5 = metadata.get("original_md5")
                    # Compare the original bytes with the official fingerprint
                    # before resizing them; transformed bytes would not match.
                    if not expected_md5:
                        raise DownloadError("Original has no official MD5 to verify source identity", 200, permanent=True)
                    with partial.open("rb") as source_file:
                        actual_md5 = base64.b64encode(hashlib.file_digest(source_file, "md5").digest()).decode()
                    if actual_md5 != expected_md5:
                        raise DownloadError("Original MD5 differs from official image metadata", 200, permanent=True)
                    md5_verified = True
                valid, error = validate_image(partial, require_jpeg=source != "original")
                if not valid:
                    raise DownloadError(f"Downloaded image failed decoding: {error}", 200, permanent=True)
                transformation = "none; source bytes retained"
                with Image.open(partial) as im:
                    input_size = list(im.size)
                    output_size = input_size
                    if source == "original":
                        angle = metadata.get("rotation")
                        # Convert large originals to a consistent usable photo.
                        # Already oriented thumbnail renditions retain their bytes.
                        rgb = im.convert("RGB")
                        if angle is not None and str(angle).strip().lower() not in {"", "nan"}:
                            rgb = rgb.rotate(float(angle), expand=True)
                            rotation = f"metadata rotation {angle} degrees counterclockwise"
                        else:
                            rgb = ImageOps.exif_transpose(im).convert("RGB")
                            rotation = "EXIF transpose (metadata rotation unavailable)"
                        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                        # This storage-size limit preserves aspect ratio. The
                        # model's square 128x128 resize happens later in cat_data.py.
                        output_size = list(rgb.size)
                        transformed = destination.with_suffix(".jpg.transform.part")
                        rgb.save(transformed, format="JPEG", quality=95)
                        transformation = f"{rotation}; RGB; longest edge <= {max_side}; JPEG quality 95"
                    else:
                        transformed = None
                if transformed is not None:
                    valid, error = validate_image(transformed)
                    if not valid:
                        raise OSError(f"Transformed image failed decoding: {error}")
                    transformed.replace(partial)
                saved_bytes = partial.stat().st_size
                partial.replace(destination)
                # Record which source succeeded and whether pixels changed.
                # This is an audit trail, not a training label or model result.
                result = {
                    "success": True, "split": split, "image_id": image_id,
                    "bytes": size, "saved_bytes": saved_bytes, "attempts": attempt,
                    "source": source, "url": url, "transformation": transformation,
                    "metadata_url": metadata_url, "effective_url": transfer["effective_url"],
                    "metadata_source": metadata.get("metadata_source", "Open Images official image metadata"),
                    "metadata_reference": metadata.get("oembed_url"),
                    "original_md5_verified": md5_verified,
                    "source_dimensions": input_size, "saved_dimensions": output_size,
                    "downloaded_at": timestamp(),
                }
                if PROVENANCE_PATH is not None:
                    with PROVENANCE_LOCK, PROVENANCE_PATH.open("a") as provenance:
                        provenance.write(json.dumps(result) + "\n")
                return result
            except (OSError, ValueError) as exc:
                if isinstance(exc, DownloadError):
                    status_code = exc.status
                last_error = f"{type(exc).__name__}: {exc}"
                partial.unlink(missing_ok=True)
                destination.with_suffix(".jpg.transform.part").unlink(missing_ok=True)
                if status_code in (403, 404, 410) or STOP.is_set() or getattr(exc, "permanent", False):
                    break
                if attempt < retries:
                    # Exponential backoff waits longer after repeated failures;
                    # a small random delay stops workers retrying in lockstep.
                    STOP.wait(min(2 ** (attempt - 1), 20) + random.uniform(0, 0.5))
        source_errors.append({"source": source, "url": url, "http_status": status_code, "attempts": attempt, "error": last_error})
    return {
        "success": False,
        "split": split,
        "image_id": image_id,
        "path": str(destination),
        "sources": source_errors,
        "deferred": thumbnail_only,
        "unavailable": not thumbnail_only and all(item["http_status"] in (403, 404, 410) for item in source_errors),
        "error": "Original/CVDF fallback deferred" if thumbnail_only else "All sources failed",
    }


# 5. RUN THE DATA WORKFLOW — command-line entry point
def main() -> int:
    global SOURCE_METADATA, SOURCE_METADATA_PATH, PROVENANCE_PATH
    # INPUTS / SETTINGS: defaults are relative to this script, so launching
    # from a different working directory does not change where it finds data.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", type=Path, default=ROOT)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "downloaded_images")
    parser.add_argument("--report", type=Path, default=ROOT / "cat_download_report.json")
    parser.add_argument("--splits", nargs="+", choices=list(ANNOTATIONS), default=list(ANNOTATIONS))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--audit-workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--url-metadata", type=Path, help="JSON mapping split -> ID -> original_url, thumbnail_url, rotation; auto-detects cat_original_urls.json")
    parser.add_argument("--supplemental-metadata", type=Path, help="Optional public-thumbnail recovery metadata; auto-detects cat_public_urls.json")
    parser.add_argument("--max-side", type=int, default=1024, help="Maximum saved edge length for original-URL fallback images.")
    parser.add_argument("--thumbnail-only", action="store_true", help="First pass: recover thumbnails without letting rate-limited originals delay the bulk download; rerun without this flag for remaining originals.")
    parser.add_argument("--public-recovery-only", action="store_true", help="Retry only IDs with supplemental public-thumbnail metadata; implies --thumbnail-only and still reports completeness against the full manifest.")
    parser.add_argument("--audit-only", action="store_true", help="Decode and report without downloading.")
    parser.add_argument("--skip-annotation-check", action="store_true", help="Skip CSV reconciliation for a quick repeat audit.")
    args = parser.parse_args()
    if args.public_recovery_only:
        args.thumbnail_only = True
    if min(args.workers, args.audit_workers, args.retries, args.max_side) < 1 or args.timeout <= 0:
        parser.error("Worker counts, retries, max-side, and timeout must be positive.")
    args.labels_dir = args.labels_dir.resolve()
    args.data_dir = args.data_dir.resolve()
    args.report = args.report.resolve()
    PROVENANCE_PATH = args.labels_dir / "cat_download_provenance.jsonl"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    # LOAD THE ADDRESS BOOK: metadata describes URLs; it does not contain images.
    metadata_path = args.url_metadata or args.labels_dir / "cat_original_urls.json"
    source_metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    # Supplemental public URLs fill recovery gaps in memory; the official
    # source metadata file is kept as a separate record of origin.
    supplemental_path = args.supplemental_metadata or args.labels_dir / "cat_public_urls.json"
    supplemental = {}
    if supplemental_path.is_file():
        supplemental = json.loads(supplemental_path.read_text())
        for split, entries in supplemental.items():
            for image_id, entry in entries.items():
                source_metadata.setdefault(split, {})[image_id] = {**source_metadata.get(split, {}).get(image_id, {}), **entry}
        print(f"Merged public-thumbnail recovery metadata from {supplemental_path}", flush=True)
    previous_path = args.labels_dir / "cat_thumbnail_bulk_report.json"
    previous_failures = {}
    if args.public_recovery_only and previous_path.is_file():
        previous_failures = {(item["split"], item["image_id"]): item for item in json.loads(previous_path.read_text()).get("failures", [])}
    SOURCE_METADATA = source_metadata
    SOURCE_METADATA_PATH = metadata_path if source_metadata else None
    if args.url_metadata and not metadata_path.is_file():
        parser.error(f"URL metadata file does not exist: {metadata_path}")
    if source_metadata:
        print(f"Using thumbnail/original URLs from {metadata_path}", flush=True)
    elif not args.audit_only:
        print("No URL metadata: only CVDF's dense subset is mirrored. For all label-positive cats, run python -m data.build_cat_sources first.", flush=True)

    def interrupt(signum, frame) -> None:
        STOP.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    lock_handle = (args.labels_dir / ".prepare_cats.lock").open("w")
    # Only one preparation/audit process may own the file lock. The filename
    # can remain after exit; an active OS lock, not its presence, blocks a run.
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another cat download/audit process is already running.")

    started = time.monotonic()
    # REPORT SETUP: counts describe acquisition and decoding, not model accuracy.
    report = {
        "started_at": timestamp(),
        "updated_at": timestamp(),
        "state": "running",
        "audit_only": args.audit_only,
        "thumbnail_only": args.thumbnail_only,
        "public_recovery_only": args.public_recovery_only,
        "source": BASE_URL,
        "url_metadata": str(metadata_path) if source_metadata else None,
        "supplemental_metadata": str(supplemental_path) if supplemental_path.is_file() else None,
        "previous_source_report": str(previous_path) if args.public_recovery_only and previous_path.is_file() else None,
        "download_provenance": str(args.labels_dir / "cat_download_provenance.jsonl"),
        "data_dir": str(args.data_dir),
        "validation": "Pillow verify(), then full load() and RGB conversion; truncated images rejected",
        "splits": {},
        "failures": [],
    }

    def save() -> None:
        report["updated_at"] = timestamp()
        report["elapsed_seconds"] = round(time.monotonic() - started, 2)
        atomic_json(args.report, report)

    try:
        # DATA SPLITS: preserve official train/validation/test membership.
        # dict.fromkeys removes repeated split arguments while keeping their order.
        for split in dict.fromkeys(args.splits):
            identifiers = read_manifest(split, args.labels_dir)
            stats = {
                "expected": len(identifiers),
                "existing_valid": 0,
                "initial_missing": 0,
                "initial_corrupt": 0,
                "downloaded": 0,
                "repaired": 0,
                "complete": 0,
                "missing": 0,
                "corrupt": 0,
                "unavailable": 0,
                "failed": 0,
                "deferred": 0,
                "download_bytes": 0,
                "sources": {},
                "manifest_verification": {"matches_annotations": None},
            }
            report["splits"][split] = stats
            if not args.skip_annotation_check:
                print(f"{split}: reconciling manifest against human-verified annotations...", flush=True)
                stats["manifest_verification"] = verify_annotation_manifest(split, args.labels_dir, identifiers)
            directory = args.data_dir / split / "cat"
            if not args.audit_only:
                directory.mkdir(parents=True, exist_ok=True)
            pending = []
            existing = []
            # Resume from disk: decode existing files first and send only
            # missing or corrupt identities to the download stage.
            corrupt_ids = set()
            for image_id in identifiers:
                path = directory / f"{image_id}.jpg"
                if path.is_file():
                    existing.append((image_id, path))
                else:
                    pending.append((image_id, path))
                    stats["initial_missing"] += 1
            print(f"{split}: fully decoding {len(existing):,} existing files; {len(pending):,} absent", flush=True)
            with ThreadPoolExecutor(max_workers=args.audit_workers) as executor:
                # A Future represents a submitted job. This mapping remembers
                # which image each result belongs to, even if jobs finish out of order.
                jobs = {executor.submit(validate_image, path): (image_id, path) for image_id, path in existing}
                for future in as_completed(jobs):
                    image_id, path = jobs[future]
                    valid, error = future.result()
                    if valid:
                        stats["existing_valid"] += 1
                    else:
                        stats["initial_corrupt"] += 1
                        corrupt_ids.add(image_id)
                        pending.append((image_id, path))
            stats["complete"] = stats["existing_valid"]
            stats["missing"] = stats["initial_missing"]
            stats["corrupt"] = stats["initial_corrupt"]
            save()
            print(f"{split}: {stats['existing_valid']:,} valid, {stats['initial_corrupt']:,} corrupt, {stats['initial_missing']:,} missing", flush=True)
            if args.audit_only:
                # Audit mode writes findings but does not fetch or replace images.
                for image_id, path in pending:
                    report["failures"].append({"split": split, "image_id": image_id, "path": str(path), "error": "corrupt" if image_id in corrupt_ids else "missing"})
                save()
                continue

            if args.public_recovery_only:
                # Recovery mode retries only IDs with new public URLs. Excluded
                # IDs stay in the completeness denominator and are marked deferred.
                eligible = set(supplemental.get(split, {}))
                postponed = [(image_id, path) for image_id, path in pending if image_id not in eligible]
                pending = [(image_id, path) for image_id, path in pending if image_id in eligible]
                stats["deferred"] += len(postponed)
                for image_id, path in postponed:
                    item = dict(previous_failures.get((split, image_id), {}))
                    item.update({"split": split, "image_id": image_id, "path": str(path), "deferred": True, "error": "No new supplemental public URL; original fallback deferred"})
                    report["failures"].append(item)
                print(f"{split}: public recovery targets {len(pending):,} missing images; {len(postponed):,} others remain deferred", flush=True)
                save()

            download_started, last_print = time.monotonic(), time.monotonic()
            # DOWNLOAD: workers perform transfers; this main loop collects their
            # returned records and updates the report as each job completes.
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                # Download concurrency hides network waiting; it does not train
                # either model or load all images into accelerator memory.
                jobs = {executor.submit(download_image, split, image_id, path, args.retries, args.timeout, source_metadata.get(split, {}).get(image_id), args.max_side, args.thumbnail_only): image_id for image_id, path in pending}
                for index, future in enumerate(as_completed(jobs), 1):
                    image_id = jobs[future]
                    result = future.result()
                    if result["success"]:
                        stats["downloaded"] += 1
                        stats["complete"] += 1
                        stats["download_bytes"] += result["bytes"]
                        stats["sources"][result["source"]] = stats["sources"].get(result["source"], 0) + 1
                        if image_id in corrupt_ids:
                            stats["repaired"] += 1
                            stats["corrupt"] -= 1
                        else:
                            stats["missing"] -= 1
                    else:
                        stats["deferred" if result.get("deferred") else "unavailable" if result["unavailable"] else "failed"] += 1
                        report["failures"].append(result)
                    now = time.monotonic()
                    if now - last_print >= 15 or index == len(pending):
                        rate = index / max(now - download_started, 0.001)
                        print(f"{split}: processed {index:,}/{len(pending):,} pending at {rate:.1f}/s; complete {stats['complete']:,}/{len(identifiers):,}; failures {stats['unavailable'] + stats['failed']}; deferred {stats['deferred']}", flush=True)
                        save()
                        last_print = now
            save()
            print(f"{split}: COMPLETE={stats['complete']:,}/{stats['expected']:,}, missing={stats['missing']}, corrupt={stats['corrupt']}, unavailable={stats['unavailable']}, failed={stats['failed']}", flush=True)

        report["all_complete"] = all(item["complete"] == item["expected"] for item in report["splits"].values())
        # OUTPUT / EXIT STATUS: 0 means every requested image is usable; 1 means
        # the run finished with missing/corrupt images still recorded in the report.
        # A finished attempt can still be incomplete. Count usable files against
        # the full requested manifests rather than just the attempts that ran.
        report["state"] = "complete" if report["all_complete"] else "incomplete"
        report["finished_at"] = timestamp()
        save()
        print(f"Report: {args.report}", flush=True)
        return 0 if report["all_complete"] else 1
    except BaseException as exc:
        report["state"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise
    finally:
        # Closing the handle releases the operating-system lock, even on error.
        lock_handle.close()


# Importing these helpers does not start downloads; running this file does.
if __name__ == "__main__":
    sys.exit(main())
