"""Pinned full-resolution public mirror. No pre-cropped 128px images are used."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import urllib.request

from data.imagenet128_source import download_one, verify, sha256

DATASET = "benjamin-paine/imagenet-1k"
REVISION = "ac6a45918fb830d6d1555b01090d7b991e8f8a4a"
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data/external/imagenet_fullframe"


def source_files():
    url = f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}?recursive=true&expand=false&limit=1000"
    entries = []
    while url:
        with urllib.request.urlopen(url, timeout=45) as response:
            entries.extend(json.load(response))
            links = response.headers.get("Link", "")
        url = next((part.split(";")[0].strip()[1:-1] for part in links.split(",") if 'rel="next"' in part), None)
        if url is not None and not url.startswith(f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}"):
            raise ValueError("Unexpected source pagination URL")
    selected = [entry for entry in entries if entry["type"] == "file" and (
        entry["path"] in ("README.md", "LICENSE") or entry["path"].startswith(("data/train-", "data/validation-")) and entry["path"].endswith(".parquet"))]
    if sum(e["path"].startswith("data/train-") for e in selected) != 310 or sum(e["path"].startswith("data/validation-") for e in selected) != 14:
        raise ValueError("Pinned full-resolution shard counts differ")
    if any(".." in Path(e["path"]).parts or "\\" in e["path"] or Path(e["path"]).is_absolute() for e in selected):
        raise ValueError("Unsafe source path")
    return selected


def download_original(folder, entry):
    target = folder / entry["path"]
    if not target.exists():
        from huggingface_hub import hf_hub_download
        try:
            hf_hub_download(repo_id=DATASET, repo_type="dataset", revision=REVISION,
                            filename=entry["path"], local_dir=folder, token=False)
        except Exception as error:
            raise RuntimeError(f"Original shard transfer failed: {entry['path']}; {type(error).__name__}") from None
    if not verify(target, entry):
        raise ValueError(f"Original source checksum differs: {entry['path']}")
    return {"path": entry["path"], "bytes": target.stat().st_size, "sha256": sha256(target),
            "source_lfs_sha256": entry.get("lfs", {}).get("oid"), "source_git_blob": entry["oid"], "verified": True}


def download(folder=DEFAULT_DATA, workers=4):
    # Process-local transfer options only. Public requests explicitly omit tokens.
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    entries = source_files()
    (folder / "source-tree.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    report = {"dataset": DATASET, "revision": REVISION, "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "public_get_only": True, "account_or_terms_acceptance_performed": False, "unlabeled_test_downloaded": False,
              "download_backend": "huggingface_hub 2.3.0 / hf_xet 1.7.1; token=False; pinned LFS SHA256 verified independently",
              "expected_bytes": sum(e["size"] for e in entries), "files": []}
    for entry in entries:
        if not entry["path"].endswith(".parquet"):
            report["files"].append(download_one(folder, entry, dataset=DATASET, revision=REVISION))
    parquet = [e for e in entries if e["path"].endswith(".parquet")]
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {pool.submit(download_original, folder, e): e for e in parquet}
    try:
        for future in as_completed(pending):
            record = future.result()
            report["files"].append(record)
            (folder / "download-provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Verified original shard {len(report['files'])}/{len(entries)}: {record['path']}", flush=True)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    (folder / "download-provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    from training.imagenet_scale import keep_windows_awake
    with keep_windows_awake():
        download()
