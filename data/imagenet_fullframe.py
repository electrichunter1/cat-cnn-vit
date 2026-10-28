"""Audit original ImageNet photographs and cache full-scene letterboxed inputs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageOps

from data.full_frame import FullFrameResize, full_frame_spec, validate_full_frame_spec
from data.imagenet128 import label_names
from data.imagenet128_source import sha256, verify
from data.imagenet_fullframe_source import DATASET, REVISION, DEFAULT_DATA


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


def prepare_cache(folder=DEFAULT_DATA, workers=8):
    import pyarrow.parquet as pq
    folder = Path(folder).resolve()
    provenance = json.loads((folder / "download-provenance.json").read_text())
    if provenance.get("revision") != REVISION or not provenance.get("completed_at_utc"):
        raise ValueError("The complete pinned full-resolution source must be downloaded first")
    entries = json.loads((folder / "source-tree.json").read_text())
    sources = [entry for entry in entries if entry["path"].endswith(".parquet")]
    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    code_hashes = {str(p).replace("\\", "/"): sha256(p) for p in
                   (Path("data/full_frame.py"), Path("data/imagenet_fullframe.py"))}
    completed = cache / "cache-audit.json"
    if completed.exists():
        result = json.loads(completed.read_text())
        if result["revision"] != REVISION or result["preprocessing_code_sha256"] != code_hashes:
            raise ValueError("Existing full-frame cache has different source or preprocessing")
        validate_full_frame_spec(result.get("preprocessing_spec"))
        return result
    report = {"dataset": DATASET, "revision": REVISION, "input_preprocessing": "letterbox",
              "preprocessing_spec": full_frame_spec(),
              "source_preprocessing": "Original variable-size photographs; EXIF orientation, RGB conversion, full-image aspect-preserving bilinear resize and mean-RGB padding to 128. No cropping.",
              "preprocessing_code_sha256": code_hashes, "images_local_only": True,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "splits": {},
              "pixel_hash_definition": "SHA256 of cached RGB uint8 CHW bytes; identical convention for both splits",
              "source_hash_definition": "SHA256 of little-endian uint32 width,height followed by oriented original RGB uint8 CHW bytes"}
    vocabulary = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, expected in (("train", 1281167), ("validation", 50000)):
            records = sorted((e for e in sources if e["path"].startswith(f"data/{split}-")), key=lambda e: e["path"])
            saved_split = cache / f"{split}-audit.json"
            if saved_split.exists():
                receipt = json.loads(saved_split.read_text())
                if receipt["revision"] != REVISION or receipt["code_hashes"] != code_hashes:
                    raise ValueError("Completed split source/code changed")
                for record in receipt["split"]["cache_files"]:
                    p = folder / record["path"]
                    if p.stat().st_size != record["bytes"] or p.stat().st_mtime_ns != record["mtime_ns"]:
                        raise ValueError("Completed split cache changed")
                names = label_names(pq.ParquetFile(folder / records[0]["path"]))
                if vocabulary is not None and vocabulary != names:
                    raise ValueError("Completed split vocabulary differs")
                vocabulary = names
                report["splits"][split] = receipt["split"]
                continue
            counts = [pq.ParquetFile(folder / e["path"]).metadata.num_rows for e in records]
            if sum(counts) != expected:
                raise ValueError("Full-resolution split row count differs")
            schemas = {"images": (np.uint8, (expected, 3, 128, 128)), "labels": (np.int64, (expected,)),
                       "pixel-sha256": (np.uint8, (expected, 32)), "source-sha256": (np.uint8, (expected, 32)),
                       "source-dimensions": (np.int32, (expected, 2)), "source-identities": ("S128", (expected,))}
            partials = {name: cache / f"{split}-{name}.partial.npy" for name in schemas}
            journal_path = cache / f"{split}-progress.json"
            journal = json.loads(journal_path.read_text()) if journal_path.exists() else None
            if journal and (journal["revision"] != REVISION or journal["code_hashes"] != code_hashes):
                raise ValueError("Partial cache belongs to different source or code; preserve and use a new folder")
            arrays = {name: (np.load(partials[name] if partials[name].exists() else partials[name].with_name(partials[name].name.replace(".partial", "")), mmap_mode="r+", allow_pickle=False) if journal else
                             np.lib.format.open_memmap(partials[name], mode="w+", dtype=dtype, shape=shape))
                      for name, (dtype, shape) in schemas.items()}
            shards = journal["shards"] if journal else []
            offset = sum(shard["rows"] for shard in shards)
            for number, (entry, shard_rows) in enumerate(zip(records, counts)):
                if not verify(folder / entry["path"], entry):
                    raise ValueError("Pinned original Parquet checksum mismatch")
                parquet = pq.ParquetFile(folder / entry["path"])
                names = label_names(parquet)
                if vocabulary is None:
                    vocabulary = names
                if names != vocabulary:
                    raise ValueError("Original shard class vocabularies differ")
                if number < len(shards):
                    if shards[number]["path"] != entry["path"] or shards[number]["rows"] != shard_rows:
                        raise ValueError("Partial-cache shard order differs")
                    continue
                begin = offset
                for batch in parquet.iter_batches(batch_size=128, columns=["image", "label"], use_threads=False):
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
                sample = parquet.read_row_group(number % parquet.num_row_groups, columns=["image", "label"]).slice(0, 1).to_pylist()[0]
                local = sum(parquet.metadata.row_group(i).num_rows for i in range(number % parquet.num_row_groups))
                live = decode_original(sample["image"])
                for kind, value in zip(("images", "pixel-sha256", "source-sha256", "source-dimensions", "source-identities"), live):
                    np.testing.assert_array_equal(arrays[kind][begin + local], value)
                if int(arrays["labels"][begin + local]) != sample["label"]:
                    raise ValueError("Independent original label replay mismatch")
                for array in arrays.values():
                    array.flush()
                shards.append({"path": entry["path"], "rows": shard_rows, "global_start": begin,
                               "sha256": entry["lfs"]["oid"], "independent_verified_source_row": begin + local})
                journal_path.write_text(json.dumps({"revision": REVISION, "code_hashes": code_hashes, "shards": shards}, indent=2) + "\n", encoding="utf-8")
                print(f"Full-frame cache {split}: {offset:,}/{expected:,}; source bytes, identity and full-scene pixels checked", flush=True)
            dims = arrays["source-dimensions"]
            split_report = {"rows": expected, "all_images_decoded": True, "class_counts": np.bincount(arrays["labels"], minlength=1000).tolist(),
                            "nonsquare_original_images": int((dims[:, 0] != dims[:, 1]).sum()),
                            "source_min_width_height": dims.min(0).tolist(), "source_max_width_height": dims.max(0).tolist(),
                            "shards": shards, "cache_files": [], "every_source_box_is_entire_oriented_photograph": True}
            arrays.clear()
            del array, dims
            for kind, path in partials.items():
                final = path.with_name(path.name.replace(".partial", ""))
                if path.exists():
                    path.replace(final)
                split_report["cache_files"].append({"path": str(final.relative_to(folder)).replace("\\", "/"), "bytes": final.stat().st_size,
                                                     "sha256": sha256(final), "mtime_ns": final.stat().st_mtime_ns})
            report["splits"][split] = split_report
            saved_split.write_text(json.dumps({"revision": REVISION, "code_hashes": code_hashes, "split": split_report}, indent=2) + "\n", encoding="utf-8")
    report["cat_mapping"] = {str(i): vocabulary[i] for i in (281, 282, 283, 284, 285)}
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    completed.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    prepare_cache()
