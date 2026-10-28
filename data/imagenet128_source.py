"""Pinned public ImageNet mirror download; no account, terms action, or code execution."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import time
import urllib.error
import urllib.request

DATASET = "benjamin-paine/imagenet-1k-128x128"
REVISION = "dd3adfd6ecfb3ef3ae26205733bf5d9d5410643b"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/external/imagenet128"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_files():
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}?recursive=true&expand=false"
    with urllib.request.urlopen(url, timeout=30) as response:
        entries = json.load(response)
    selected = [entry for entry in entries if entry["type"] == "file" and
                (entry["path"] in ("README.md", "LICENSE") or
                 entry["path"].startswith(("data/train-", "data/validation-")) and entry["path"].endswith(".parquet"))]
    if sum(entry["path"].startswith("data/train-") for entry in selected) != 13:
        raise ValueError("Pinned source does not contain thirteen training shards")
    if sum(entry["path"].startswith("data/validation-") for entry in selected) != 1:
        raise ValueError("Pinned source does not contain one validation shard")
    if {entry["path"] for entry in selected if not entry["path"].endswith(".parquet")} != {"README.md", "LICENSE"}:
        raise ValueError("Pinned source is missing its README or LICENSE file")
    for entry in selected:
        path = PurePosixPath(entry["path"])
        if path.is_absolute() or ".." in path.parts or "\\" in entry["path"]:
            raise ValueError("Unsafe source path")
    return selected


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        return False
    if entry.get("lfs"):
        return sha256(path) == entry["lfs"]["oid"]
    raw = path.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == entry["oid"]


def download_one(folder, entry, *, dataset=DATASET, revision=REVISION):
    target = folder / entry["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not verify(target, entry):
            raise ValueError(f"Existing source file differs; preserved: {entry['path']}")
    else:
        temporary = target.with_name(target.name + ".part")
        for attempt in range(3):
            try:
                url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{entry['path']}?download=true"
                with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                if not verify(temporary, entry):
                    raise ValueError(f"Pinned file hash/size mismatch: {entry['path']}")
                temporary.replace(target)
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt == 2:
                    raise RuntimeError(f"Pinned download failed after three attempts: {entry['path']}") from None
                time.sleep(2 ** attempt)
    return {"path": entry["path"], "bytes": target.stat().st_size, "sha256": sha256(target),
            "source_lfs_sha256": entry.get("lfs", {}).get("oid"), "source_git_blob": entry["oid"], "verified": True}


def download(folder=DEFAULT_DATA, workers=2):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    entries = source_files()
    report = {"dataset": DATASET, "revision": REVISION, "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "public_get_only": True, "account_or_terms_acceptance_performed": False,
              "unlabeled_test_downloaded": False, "expected_bytes": sum(entry["size"] for entry in entries), "files": []}
    (folder / "source-tree.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    # Download the two small source documents first, including the empty LICENSE.
    documents = [entry for entry in entries if not entry["path"].endswith(".parquet")]
    for entry in documents:
        report["files"].append(download_one(folder, entry))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, folder, entry) for entry in entries if entry["path"].endswith(".parquet")]
        for future in as_completed(futures):
            checked = future.result()
            report["files"].append(checked)
            (folder / "download-provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Verified pinned source {checked['path']} ({checked['bytes']} bytes)", flush=True)
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["license_file_bytes"] = (folder / "LICENSE").stat().st_size
    (folder / "download-provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    checked = download()
    print(json.dumps({"completed_files": len(checked["files"]), "expected_bytes": checked["expected_bytes"], "license_file_bytes": checked["license_file_bytes"]}, indent=2))
