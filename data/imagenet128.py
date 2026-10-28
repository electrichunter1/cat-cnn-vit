"""Audited uint8 cache and frozen primary-class ImageNet binary subsets.

Other primary classes are not verified absence of incidental cats.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from data.imagenet128_source import DEFAULT_DATA, DATASET, REVISION, sha256, verify

CAT_CLASSES = (281, 282, 283, 284, 285)
CAT_NAMES = ("tabby", "tiger cat", "Persian cat", "Siamese", "Egyptian cat")
SIZES = (1000, 10000, 100000, 1000000)


def label_names(parquet):
    metadata = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
    names = metadata["info"]["features"]["label"]["names"]
    if not isinstance(names, list) or len(names) < 1000:
        raise ValueError("Unexpected class vocabulary")
    for index, expected in zip(CAT_CLASSES, CAT_NAMES):
        if expected.casefold() not in names[index].casefold():
            raise ValueError("Parquet class mapping differs from verified domestic-cat map")
    return names


def decode_rgb(record):
    if not record.get("bytes"):
        raise ValueError("Image bytes missing; external paths are never fetched")
    with Image.open(io.BytesIO(record["bytes"])) as image:
        if image.size != (128, 128):
            raise ValueError(f"Unexpected released-image dimensions: {image.size}")
        pixels = np.array(image.convert("RGB"), dtype=np.uint8)
    canonical = np.ascontiguousarray(pixels.transpose(2, 0, 1))
    return pixels, np.frombuffer(hashlib.sha256(canonical.tobytes()).digest(), dtype=np.uint8).copy()


def prepare_cache(folder=DEFAULT_DATA, workers=8):
    import pyarrow.parquet as pq
    folder = Path(folder).resolve()
    provenance = json.loads((folder / "download-provenance.json").read_text(encoding="utf-8"))
    if provenance.get("revision") != REVISION or not provenance.get("completed_at_utc"):
        raise ValueError("All pinned downloads must finish before cache preparation")
    entries = json.loads((folder / "source-tree.json").read_text(encoding="utf-8"))
    sources = [entry for entry in entries if entry["path"].endswith(".parquet")]
    if any(not verify(folder / entry["path"], entry) for entry in sources):
        raise ValueError("Pinned Parquet changed after download")
    cache = folder / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    complete = cache / "cache-audit.json"
    if complete.exists():
        existing = json.loads(complete.read_text())
        if existing["revision"] != REVISION:
            raise ValueError("Existing cache belongs to another source revision")
        return existing
    report = {"dataset": DATASET, "revision": REVISION,
              "source_preprocessing": "Provider center-square crop, Lanczos to 256 then 128; no additional cache crop/resize",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "splits": {},
              "license_file_bytes": provenance["license_file_bytes"],
              "license_scope": "README retains noncommercial research/education terms; LICENSE file itself is empty. No account or terms acceptance performed.",
              "images_local_only": True}
    report["pixel_hash_definition"] = "SHA256 of decoded RGB uint8 CHW bytes, identically for both splits"
    vocabulary = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, expected in (("train", 1281167), ("validation", 50000)):
            records = sorted((entry for entry in sources if entry["path"].startswith(f"data/{split}-")), key=lambda entry: entry["path"])
            row_counts = []
            for entry in records:
                parquet = pq.ParquetFile(folder / entry["path"])
                names = label_names(parquet)
                if vocabulary is None:
                    vocabulary = names
                if names != vocabulary:
                    raise ValueError("Class vocabularies differ between shards")
                row_counts.append(parquet.metadata.num_rows)
            rows = sum(row_counts)
            if rows != expected:
                raise ValueError(f"Actual {split} rows differ from card: {rows}")
            paths = {kind: cache / f"{split}-{kind}.partial.npy" for kind in ("images", "labels", "pixel-sha256")}
            images = np.lib.format.open_memmap(paths["images"], mode="w+", dtype=np.uint8, shape=(rows, 3, 128, 128))
            labels = np.lib.format.open_memmap(paths["labels"], mode="w+", dtype=np.int64, shape=(rows,))
            hashes = np.lib.format.open_memmap(paths["pixel-sha256"], mode="w+", dtype=np.uint8, shape=(rows, 32))
            offset, shards = 0, []
            for entry, shard_rows in zip(records, row_counts):
                begin = offset
                parquet = pq.ParquetFile(folder / entry["path"])
                for batch in parquet.iter_batches(batch_size=256, columns=["image", "label"], use_threads=False):
                    batch_labels = batch.column("label").to_numpy(zero_copy_only=False)
                    if batch.column("label").null_count or not np.issubdtype(batch_labels.dtype, np.integer) or ((batch_labels < 0) | (batch_labels >= 1000)).any():
                        raise ValueError("Unknown/unlabeled class in a labeled split")
                    for pixels, digest in pool.map(decode_rgb, batch.column("image").to_pylist()):
                        images[offset], hashes[offset] = pixels.transpose(2, 0, 1), digest
                        offset += 1
                    labels[offset - len(batch):offset] = batch_labels
                if offset - begin != shard_rows:
                    raise ValueError("Decoded rows differ from Parquet row count")
                images.flush(); labels.flush(); hashes.flush()
                shards.append({"path": entry["path"], "rows": shard_rows, "global_start": begin,
                               "sha256": entry["lfs"]["oid"]})
                print(f"Decoded {split}: {offset:,}/{rows:,}; dimensions and pixel hashes checked", flush=True)
            checks = []
            generator = np.random.default_rng(42)
            for entry, shard in zip(records, shards):
                parquet = pq.ParquetFile(folder / entry["path"])
                group = int(generator.integers(parquet.num_row_groups))
                table = parquet.read_row_group(group, columns=["image", "label"])
                local = int(generator.integers(table.num_rows))
                row = sum(parquet.metadata.row_group(i).num_rows for i in range(group)) + local
                item = table.slice(local, 1).to_pylist()[0]
                pixels, digest = decode_rgb(item["image"])
                identity = shard["global_start"] + row
                if not np.array_equal(images[identity].transpose(1, 2, 0), pixels) or labels[identity] != item["label"] or not np.array_equal(hashes[identity], digest):
                    raise ValueError("Independent source/cache correspondence failed")
                checks.append({"source": entry["path"], "row_in_shard": row, "global_row": identity,
                               "class_id": int(labels[identity]), "pixels_match": True})
            counts = np.bincount(labels, minlength=1000).tolist()
            report["splits"][split] = {"rows": rows, "all_images_decoded": True, "class_counts": counts,
                                       "cat_counts": {str(i): counts[i] for i in CAT_CLASSES},
                                       "shards": shards, "independent_pixel_checks": checks}
            del images, labels, hashes
            for path in paths.values():
                path.replace(path.with_name(path.name.replace(".partial", "")))
            report["splits"][split]["cache_files"] = []
            for kind in paths:
                path = cache / f"{split}-{kind}.npy"
                report["splits"][split]["cache_files"].append({
                    "path": str(path.relative_to(folder)), "bytes": path.stat().st_size,
                    "sha256": sha256(path), "mtime_ns": path.stat().st_mtime_ns,
                })
    report["cat_mapping"] = {str(index): vocabulary[index] for index in CAT_CLASSES}
    report["feature_vocabulary_entries"] = len(vocabulary)
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    complete.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def unique_candidates(labels, pixel_hashes, excluded_hashes=None):
    """Keep one exact RGB identity; reject contradictory binary-label groups."""
    keys = np.asarray(pixel_hashes).view("V32").reshape(-1)
    unique, first, inverse, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    binary = np.isin(labels, CAT_CLASSES).astype(np.int8)
    low, high = np.full(len(unique), 2, dtype=np.int8), np.full(len(unique), -1, dtype=np.int8)
    np.minimum.at(low, inverse, binary); np.maximum.at(high, inverse, binary)
    allowed = low == high
    cross = np.zeros(len(unique), dtype=bool)
    if excluded_hashes is not None:
        cross = np.isin(unique, np.asarray(excluded_hashes).view("V32").reshape(-1))
        allowed &= ~cross
    return np.sort(first[allowed]), {"rows": len(labels), "unique_pixel_hashes": len(unique),
                                    "duplicate_rows": int((counts - 1).sum()),
                                    "conflicting_binary_hash_groups": int((low != high).sum()),
                                    "cross_split_hash_groups_excluded": int(cross.sum()),
                                    "eligible_unique_rows": int(allowed.sum())}


def freeze_indices(train_labels, train_candidates, test_labels, test_candidates, seed=42):
    """Proposed seed-locked protocol; no replacement or duplicated row IDs."""
    rng = np.random.default_rng(seed)
    pools = {i: rng.permutation(train_candidates[train_labels[train_candidates] == i]) for i in CAT_CLASSES}
    if any(len(pool) < 1200 for pool in pools.values()):
        raise ValueError("Fewer than 1200 eligible cats in a breed; reserve+1000 protocol infeasible")
    negative = rng.permutation(train_candidates[~np.isin(train_labels[train_candidates], CAT_CLASSES)])
    if len(negative) < 996000:
        raise ValueError("Too few negatives for reserve plus unique 1m subset")
    validation = np.concatenate([*(pools[i][:200] for i in CAT_CLASSES), negative[:1000]])
    result = {"validation": rng.permutation(validation)}
    for size in SIZES:
        per_breed = size // 1000
        selected = np.concatenate([*(pools[i][200:200 + per_breed] for i in CAT_CLASSES),
                                   negative[1000:1000 + size - 5 * per_breed]])
        result[f"train_{size}"] = rng.permutation(selected)
    positive = test_candidates[np.isin(test_labels[test_candidates], CAT_CLASSES)]
    negative = test_candidates[~np.isin(test_labels[test_candidates], CAT_CLASSES)]
    if len(positive) != 250 or len(negative) < 250:
        raise ValueError("Unique final-test cat count is not 250; headline protocol needs review")
    result["balanced_test"] = rng.permutation(np.concatenate([positive, rng.choice(negative, 250, replace=False)]))
    return result


class CachedImages(Dataset):
    """Reopen uint8 memory maps inside Windows workers; never pickle pixels."""
    def __init__(self, cache, split, indices):
        self.cache, self.split = str(cache), split
        chosen = np.asarray(indices)
        if chosen.ndim != 1 or not np.issubdtype(chosen.dtype, np.integer):
            raise ValueError("Row identities must be a one-dimensional integer array")
        self.indices = chosen.astype(np.int64, copy=False)
        self.images = None
        labels = np.load(Path(cache) / f"{split}-labels.npy", mmap_mode="r", allow_pickle=False)
        if (self.indices < 0).any() or (self.indices >= len(labels)).any():
            raise ValueError("Row identity outside the source split")
        self.targets = np.isin(labels[self.indices], CAT_CLASSES).astype(np.int64)

    def __len__(self):
        return len(self.indices)

    def __getstate__(self):
        result = self.__dict__.copy(); result["images"] = None
        return result

    def close(self):
        self.images = None

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(Path(self.cache) / f"{self.split}-images.npy", mmap_mode="r", allow_pickle=False)
        return torch.from_numpy(np.array(self.images[self.indices[index]], copy=True)), int(self.targets[index]), int(self.indices[index])


class FullCoverageBatches(Sampler):
    """Evenly sized batches at most B; spread cats; visit every ID exactly once."""
    def __init__(self, targets, batch_size=256, seed=42):
        self.targets = np.asarray(targets)
        if len(self.targets) == 0 or batch_size < 1 or not np.isin(self.targets, (0, 1)).all():
            raise ValueError("Invalid targets or batch size")
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0

    def __len__(self):
        return math.ceil(len(self.targets) / self.batch_size)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        cats = rng.permutation(np.flatnonzero(self.targets == 1))
        negative = rng.permutation(np.flatnonzero(self.targets == 0))
        batches, count = len(self), len(self.targets)
        plans, visited = [], 0
        for batch in range(batches):
            size = count // batches + (batch < count % batches)
            positives = ((visited + size) * len(cats)) // count - (visited * len(cats)) // count
            plans.append((size, positives)); visited += size
        rng.shuffle(plans)
        cat_offset = negative_offset = 0
        for size, positives in plans:
            chosen = np.concatenate([cats[cat_offset:cat_offset + positives],
                                     negative[negative_offset:negative_offset + size - positives]])
            cat_offset += positives; negative_offset += size - positives
            if len(chosen) != size:
                raise ValueError("Stratified batching infeasible for this ratio")
            yield rng.permutation(chosen).tolist()
        if cat_offset != len(cats) or negative_offset != len(negative):
            raise RuntimeError("Epoch coverage failed")
