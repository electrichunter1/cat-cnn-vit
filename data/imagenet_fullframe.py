"""Audit original ImageNet photographs and cache full-scene letterboxed inputs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import uuid

import numpy as np
from PIL import Image, ImageOps

from data.full_frame import FullFrameResize, full_frame_spec, validate_full_frame_spec
from data.imagenet128 import label_names
from data.imagenet128_source import sha256, verify
from data.imagenet_fullframe_source import DATASET, REVISION, DEFAULT_DATA

SPLIT_ROWS = {"train": 1281167, "validation": 50000}
SPLIT_SHARDS = {"train": 310, "validation": 14}
POLL_SECONDS = 15
ROOT = Path(__file__).resolve().parents[1]
PREPARATION_SOURCES = ("data/full_frame.py", "data/cat_data.py", "data/imagenet_fullframe.py",
                       "data/imagenet_fullframe_source.py", "data/imagenet128.py", "data/imagenet128_source.py",
                       "scripts/prepare_fullframe_imagenet.py", "models/execution.py")


def _code_hashes():
    return {name: sha256(ROOT / name) for name in PREPARATION_SOURCES}


def _assert_unchanged(folder, code_hashes, manifest_hash):
    if _code_hashes() != code_hashes or sha256(folder / "source-tree.json") != manifest_hash:
        raise ValueError("Preparation code or pinned source manifest changed during preparation")


def atomic_json(path, value):
    """Commit a complete receipt; interrupted writes leave the previous one usable."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _schemas(rows):
    return {"images": (np.uint8, (rows, 3, 128, 128)), "labels": (np.int64, (rows,)),
            "pixel-sha256": (np.uint8, (rows, 32)), "source-sha256": (np.uint8, (rows, 32)),
            "source-dimensions": (np.int32, (rows, 2)), "source-identities": ("S128", (rows,))}


def _digest(value, length=64):
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def _source_manifest(folder):
    entries = json.loads((folder / "source-tree.json").read_text(encoding="utf-8"))
    paths = {"README.md", "LICENSE"}
    for split, count in SPLIT_SHARDS.items():
        paths.update(f"data/{split}-{i:05d}-of-{count:05d}.parquet" for i in range(count))
    if (not isinstance(entries, list) or len(entries) != len(paths)
            or any(not isinstance(e, dict) for e in entries)
            or {e.get("path") for e in entries} != paths):
        raise ValueError("Pinned source manifest file coverage differs")
    for entry in entries:
        if (entry.get("type") != "file" or type(entry.get("size")) is not int or entry["size"] < 0
                or not _digest(entry.get("oid"), 40)):
            raise ValueError("Invalid pinned source manifest record")
        if entry["path"].endswith(".parquet") and (
                not _digest(entry.get("lfs", {}).get("oid")) or entry["size"] <= 0
                or entry.get("lfs", {}).get("size") != entry["size"]):
            raise ValueError("Original Parquet requires a pinned LFS size and SHA256")
    return entries


def _read_provenance(folder, wait):
    # The already-running downloader rewrites this file in place. A torn read is
    # pending, never evidence of completion or a verified source file.
    while True:
        try:
            value = json.loads((folder / "download-provenance.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, PermissionError) as error:
            if not wait:
                raise ValueError("Readable pinned download provenance is required") from error
            time.sleep(POLL_SECONDS)
            continue
        if not isinstance(value, dict) or value.get("dataset") != DATASET or value.get("revision") != REVISION:
            raise ValueError("Downloaded source dataset or revision differs")
        return value


def _provenance_records(provenance, entries):
    expected = {entry["path"]: entry for entry in entries}
    files = provenance.get("files")
    if not isinstance(files, list):
        raise ValueError("Download provenance files must be a list")
    records = {}
    for record in files:
        if not isinstance(record, dict):
            raise ValueError("Invalid download provenance record")
        path = record.get("path")
        if path not in expected or path in records:
            raise ValueError("Unknown or duplicate download provenance path")
        entry = expected[path]
        pinned_lfs = entry.get("lfs", {}).get("oid")
        if (record.get("verified") is not True or type(record.get("bytes")) is not int
                or record["bytes"] != entry["size"] or not _digest(record.get("sha256"))
                or record.get("source_git_blob") != entry["oid"]
                or record.get("source_lfs_sha256") != pinned_lfs
                or (pinned_lfs is not None and record["sha256"] != pinned_lfs)):
            raise ValueError(f"Verified download receipt differs from pinned source: {path}")
        records[path] = record
    return records


def _verified_source(folder, entry, entries, wait):
    while True:
        provenance = _read_provenance(folder, wait)
        records = _provenance_records(provenance, entries)
        if entry["path"] in records:
            try:
                valid = verify(folder / entry["path"], entry)
            except FileNotFoundError as error:
                raise ValueError("A certified original source file is missing") from error
            if not valid:
                raise ValueError("Pinned original Parquet checksum mismatch")
            return
        if provenance.get("completed_at_utc") or not wait:
            raise ValueError("Pinned source has no verified download receipt")
        time.sleep(POLL_SECONDS)


def _completed_provenance(folder, entries, wait):
    while True:
        provenance = _read_provenance(folder, wait)
        records = _provenance_records(provenance, entries)
        if provenance.get("completed_at_utc"):
            if set(records) != {entry["path"] for entry in entries}:
                raise ValueError("Completed download does not cover the exact pinned manifest")
            # Parquets are independently rehashed before opening each shard.
            # Independently check the two source documents before the final gate.
            for entry in entries:
                if not entry["path"].endswith(".parquet"):
                    path = folder / entry["path"]
                    if not verify(path, entry) or sha256(path) != records[entry["path"]]["sha256"]:
                        raise ValueError("Pinned source document checksum mismatch")
            return provenance
        if not wait:
            raise ValueError("The complete pinned full-resolution source must be downloaded first")
        time.sleep(POLL_SECONDS)


def _segment_hashes(arrays, start, stop):
    result = {}
    for name, array in arrays.items():
        digest = hashlib.sha256()
        for begin in range(start, stop, 128):
            digest.update(memoryview(np.ascontiguousarray(array[begin:min(begin + 128, stop)])).cast("B"))
        result[name] = digest.hexdigest()
    return result


def _validate_shards(shards, records, expected, kinds, complete=False):
    if not isinstance(shards, list) or len(shards) > len(records):
        raise ValueError("Invalid partial-cache shard count")
    offset = 0
    for shard, entry in zip(shards, records):
        if (not isinstance(shard, dict) or shard.get("path") != entry["path"]
                or shard.get("sha256") != entry["lfs"]["oid"]
                or type(shard.get("global_start")) is not int or shard["global_start"] != offset
                or type(shard.get("rows")) is not int or shard["rows"] <= 0):
            raise ValueError("Partial-cache shard prefix, checksum or offset differs")
        offset += shard["rows"]
        segments = shard.get("cache_segment_sha256")
        replay = shard.get("independent_verified_source_row")
        if (offset > expected or not isinstance(segments, dict) or set(segments) != set(kinds)
                or any(not _digest(value) for value in segments.values())
                or type(replay) is not int or not shard["global_start"] <= replay < offset):
            raise ValueError("Invalid partial-cache segment proof or row count")
    if complete and (len(shards) != len(records) or offset != expected):
        raise ValueError("Completed split shard totals differ")
    return offset


def _close_arrays(arrays):
    # Close explicitly on Windows before any .partial.npy rename, including a
    # restart where every shard was already journaled and no flush loop ran.
    for mapping in arrays.values():
        try:
            mapping.flush()
        finally:
            mapping._mmap.close()
    arrays.clear()


def _validate_context(receipt, code_hashes, manifest_hash, code_field="code_hashes"):
    if (receipt.get("dataset") != DATASET or receipt.get("revision") != REVISION
            or receipt.get(code_field) != code_hashes or receipt.get("source_tree_sha256") != manifest_hash):
        raise ValueError("Existing full-frame cache source, manifest or preprocessing code changed")


def _verify_cache_files(folder, split, receipt, schemas):
    expected = {f"cache/{split}-{name}.npy": (dtype, shape) for name, (dtype, shape) in schemas.items()}
    files = receipt.get("cache_files", [])
    if len(files) != len(expected) or {record.get("path") for record in files} != set(expected):
        raise ValueError("Completed split cache file coverage differs")
    for record in files:
        path = folder / record["path"]
        if (path.stat().st_size != record["bytes"] or path.stat().st_mtime_ns != record["mtime_ns"]
                or sha256(path) != record["sha256"]):
            raise ValueError("Completed split cache changed")
        mapping = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            dtype, shape = expected[record["path"]]
            if mapping.dtype != np.dtype(dtype) or mapping.shape != shape:
                raise ValueError("Completed cache array schema differs")
        finally:
            mapping._mmap.close()


def verify_preparation_inputs(folder, audit):
    """Recheck final gates before publishing frozen memberships and their recipe."""
    folder = Path(folder).resolve()
    _assert_unchanged(folder, audit["preprocessing_code_sha256"], audit["source_tree_sha256"])
    _completed_provenance(folder, _source_manifest(folder), False)
    _assert_unchanged(folder, audit["preprocessing_code_sha256"], audit["source_tree_sha256"])


def decode_original(record):
    if not record.get("bytes") or not record.get("path"):
        raise ValueError("Original image bytes and source identity are both required")
    identity = record["path"].encode("ascii")
    if len(identity) > 128:
        raise ValueError("Source identity exceeds its fixed audited cache width")
    with Image.open(io.BytesIO(record["bytes"])) as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
        width, height = original.size
        original_pixels = np.ascontiguousarray(np.array(original).transpose(2, 0, 1))
        source_hash = hashlib.sha256(struct.pack("<II", width, height) + original_pixels.tobytes()).digest()
        pixels = np.ascontiguousarray(np.array(FullFrameResize(128)(original)).transpose(2, 0, 1))
    return (pixels, np.frombuffer(hashlib.sha256(pixels.tobytes()).digest(), dtype=np.uint8),
            np.frombuffer(source_hash, dtype=np.uint8), np.array([width, height], dtype=np.int32), identity)


def prepare_cache(folder=DEFAULT_DATA, workers=8, wait_for_verified_source=False):
    """Decode verified sorted shards, optionally waiting while downloads continue.

    Waiting changes availability only. It never makes partial source or cache
    state eligible for a completed audit, frozen membership or training.
    """
    import pyarrow.parquet as pq
    folder = Path(folder).resolve()
    manifest_hash = sha256(folder / "source-tree.json")
    entries = _source_manifest(folder)
    code_hashes = _code_hashes()
    _assert_unchanged(folder, code_hashes, manifest_hash)
    if not wait_for_verified_source:
        _completed_provenance(folder, entries, False)
    sources = [entry for entry in entries if entry["path"].endswith(".parquet")]
    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    context = {"dataset": DATASET, "revision": REVISION, "code_hashes": code_hashes,
               "source_tree_sha256": manifest_hash}
    completed = cache / "cache-audit.json"
    if completed.exists():
        result = json.loads(completed.read_text(encoding="utf-8"))
        _validate_context(result, code_hashes, manifest_hash, "preprocessing_code_sha256")
        validate_full_frame_spec(result.get("preprocessing_spec"))
        _completed_provenance(folder, entries, wait_for_verified_source)
        if set(result.get("splits", {})) != set(SPLIT_ROWS):
            raise ValueError("Completed cache split coverage differs")
        for split, expected in SPLIT_ROWS.items():
            records = sorted((e for e in sources if e["path"].startswith(f"data/{split}-")), key=lambda e: e["path"])
            _validate_shards(result["splits"][split]["shards"], records, expected, _schemas(expected), complete=True)
            for entry in records:
                _verified_source(folder, entry, entries, wait_for_verified_source)
            _verify_cache_files(folder, split, result["splits"][split], _schemas(expected))
        _assert_unchanged(folder, code_hashes, manifest_hash)
        return result
    report = {"dataset": DATASET, "revision": REVISION, "input_preprocessing": "letterbox",
              "preprocessing_spec": full_frame_spec(),
              "source_preprocessing": "Original variable-size photographs; EXIF orientation, RGB conversion, full-image aspect-preserving bilinear resize and mean-RGB padding to 128. No cropping.",
              "preprocessing_code_sha256": code_hashes, "source_tree_sha256": manifest_hash, "images_local_only": True,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "splits": {},
              "pixel_hash_definition": "SHA256 of cached RGB uint8 CHW bytes; identical convention for both splits",
              "source_hash_definition": "SHA256 of little-endian uint32 width,height followed by oriented original RGB uint8 CHW bytes"}
    vocabulary = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, expected in SPLIT_ROWS.items():
            records = sorted((e for e in sources if e["path"].startswith(f"data/{split}-")), key=lambda e: e["path"])
            schemas = _schemas(expected)
            saved_split = cache / f"{split}-audit.json"
            if saved_split.exists():
                receipt = json.loads(saved_split.read_text(encoding="utf-8"))
                _validate_context(receipt, code_hashes, manifest_hash)
                _validate_shards(receipt["split"]["shards"], records, expected, schemas, complete=True)
                _verify_cache_files(folder, split, receipt["split"], schemas)
                metadata_rows = 0
                for entry, shard in zip(records, receipt["split"]["shards"]):
                    _verified_source(folder, entry, entries, wait_for_verified_source)
                    _assert_unchanged(folder, code_hashes, manifest_hash)
                    parquet = pq.ParquetFile(folder / entry["path"])
                    try:
                        names = label_names(parquet)
                        if vocabulary is not None and vocabulary != names:
                            raise ValueError("Completed split vocabulary differs")
                        vocabulary = names
                        if parquet.metadata.num_rows != shard["rows"]:
                            raise ValueError("Completed split source row count changed")
                        metadata_rows += parquet.metadata.num_rows
                    finally:
                        parquet.close()
                if metadata_rows != expected:
                    raise ValueError("Completed split metadata total differs")
                report["splits"][split] = receipt["split"]
                continue
            partials = {name: cache / f"{split}-{name}.partial.npy" for name in schemas}
            journal_path = cache / f"{split}-progress.json"
            journal = json.loads(journal_path.read_text(encoding="utf-8")) if journal_path.exists() else None
            if journal is not None:
                _validate_context(journal, code_hashes, manifest_hash)
            shards = journal["shards"] if journal is not None else []
            offset = _validate_shards(shards, records, expected, schemas)
            resumed = len(shards)
            arrays = {}
            try:
                for name, (dtype, shape) in schemas.items():
                    partial = partials[name]
                    final = partial.with_name(partial.name.replace(".partial", ""))
                    if journal is not None:
                        arrays[name] = np.load(partial if partial.exists() else final, mmap_mode="r+", allow_pickle=False)
                    else:
                        if final.exists():
                            raise ValueError("Final cache array exists without its journal")
                        arrays[name] = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=shape)
                    if arrays[name].dtype != np.dtype(dtype) or arrays[name].shape != shape:
                        raise ValueError("Partial cache array schema differs")
                if journal is None:
                    atomic_json(journal_path, {**context, "shards": shards})
                metadata_rows = 0
                for number, entry in enumerate(records):
                    _verified_source(folder, entry, entries, wait_for_verified_source)
                    _assert_unchanged(folder, code_hashes, manifest_hash)
                    parquet = pq.ParquetFile(folder / entry["path"])
                    try:
                        shard_rows = parquet.metadata.num_rows
                        if shard_rows <= 0 or metadata_rows + shard_rows > expected:
                            raise ValueError("Full-resolution split row count exceeds expected total")
                        metadata_rows += shard_rows
                        names = label_names(parquet)
                        if vocabulary is None:
                            vocabulary = names
                        if names != vocabulary:
                            raise ValueError("Original shard class vocabularies differ")
                        if number < resumed:
                            shard = shards[number]
                            if shard["rows"] != shard_rows:
                                raise ValueError("Partial-cache shard row count differs")
                            if _segment_hashes(arrays, shard["global_start"], shard["global_start"] + shard_rows) != shard["cache_segment_sha256"]:
                                raise ValueError("Completed partial-cache segment changed")
                            continue
                        begin = offset
                        if begin + shard_rows > expected:
                            raise ValueError("Decoded shard would exceed allocated cache")
                        for batch in parquet.iter_batches(batch_size=128, columns=["image", "label"], use_threads=False):
                            if offset + len(batch) > begin + shard_rows:
                                raise ValueError("Decoded rows exceed shard metadata count")
                            labels = batch.column("label").to_numpy(zero_copy_only=False)
                            if batch.column("label").null_count or not np.issubdtype(labels.dtype, np.integer) or ((labels < 0) | (labels >= 1000)).any():
                                raise ValueError("Unknown original source label")
                            for decoded in pool.map(decode_original, batch.column("image").to_pylist()):
                                for kind, value in zip(("images", "pixel-sha256", "source-sha256", "source-dimensions", "source-identities"), decoded):
                                    arrays[kind][offset] = value
                                offset += 1
                            arrays["labels"][offset - len(batch):offset] = labels
                        if offset - begin != shard_rows:
                            raise ValueError("Decoded original row count differs")
                        # Re-read a deterministic source record independently of the cache writer.
                        group = number % parquet.num_row_groups
                        sample = parquet.read_row_group(group, columns=["image", "label"]).slice(0, 1).to_pylist()[0]
                        local = sum(parquet.metadata.row_group(i).num_rows for i in range(group))
                        live = decode_original(sample["image"])
                        for kind, value in zip(("images", "pixel-sha256", "source-sha256", "source-dimensions", "source-identities"), live):
                            np.testing.assert_array_equal(arrays[kind][begin + local], value)
                        if int(arrays["labels"][begin + local]) != sample["label"]:
                            raise ValueError("Independent original label replay mismatch")
                        for mapping in arrays.values():
                            mapping.flush()
                        del mapping
                        shards.append({"path": entry["path"], "rows": shard_rows, "global_start": begin,
                                       "sha256": entry["lfs"]["oid"], "independent_verified_source_row": begin + local,
                                       "cache_segment_sha256": _segment_hashes(arrays, begin, offset)})
                        atomic_json(journal_path, {**context, "shards": shards})
                        print(f"Full-frame cache {split}: {offset:,}/{expected:,}; source bytes, identity and full-scene pixels checked", flush=True)
                    finally:
                        parquet.close()
                if offset != expected or metadata_rows != expected:
                    raise ValueError("Actual decoded and metadata split totals differ from expected")
                _validate_shards(shards, records, expected, schemas, complete=True)
                dims = arrays["source-dimensions"]
                split_report = {"rows": offset, "metadata_rows": metadata_rows, "all_images_decoded": True,
                                "class_counts": np.bincount(arrays["labels"], minlength=1000).tolist(),
                                "nonsquare_original_images": int((dims[:, 0] != dims[:, 1]).sum()),
                                "source_min_width_height": dims.min(0).tolist(), "source_max_width_height": dims.max(0).tolist(),
                                "shards": shards, "cache_files": [], "every_source_box_is_entire_oriented_photograph": True}
                del dims
            finally:
                _close_arrays(arrays)
            for kind, path in partials.items():
                final = path.with_name(path.name.replace(".partial", ""))
                if path.exists():
                    path.replace(final)
                split_report["cache_files"].append({"path": str(final.relative_to(folder)).replace("\\", "/"), "bytes": final.stat().st_size,
                                                     "sha256": sha256(final), "mtime_ns": final.stat().st_mtime_ns})
            report["splits"][split] = split_report
            atomic_json(saved_split, {**context, "split": split_report})
    _completed_provenance(folder, entries, wait_for_verified_source)
    _assert_unchanged(folder, code_hashes, manifest_hash)
    report["cat_mapping"] = {str(i): vocabulary[i] for i in (281, 282, 283, 284, 285)}
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(completed, report)
    return report


if __name__ == "__main__":
    prepare_cache()
