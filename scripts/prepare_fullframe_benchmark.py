"""Prepare a bounded real-training-image cache for hardware benchmarks only."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq

from data.full_frame import full_frame_spec
from data.imagenet128 import CAT_CLASSES, label_names
from data.imagenet128_source import verify, sha256
from data.imagenet_fullframe import decode_original
from data.imagenet_fullframe_source import DEFAULT_DATA, DATASET, REVISION
from training.imagenet_scale import keep_windows_awake


def main():
    output = DEFAULT_DATA / "benchmark-51200"
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if (output / "provenance.json").exists():
        print("Benchmark cache already prepared; preserving it", flush=True)
        return
    entries = {e["path"]: e for e in json.loads((DEFAULT_DATA / "source-tree.json").read_text())}
    pixels = np.lib.format.open_memmap(cache / "train-images.npy", mode="w+", dtype=np.uint8, shape=(51200, 3, 128, 128))
    labels = np.lib.format.open_memmap(cache / "train-labels.npy", mode="w+", dtype=np.int64, shape=(51200,))
    dimensions = np.lib.format.open_memmap(cache / "source-dimensions.npy", mode="w+", dtype=np.int32, shape=(51200, 2))
    counts = {i: 0 for i in CAT_CLASSES}
    quotas = {i: 51 + (i == 281) for i in CAT_CLASSES}
    offset, negatives, sources = 0, 0, []
    with (output / "source-manifest.csv").open("w", encoding="utf-8", newline="") as handle, ThreadPoolExecutor(max_workers=8) as pool:
        writer = csv.writer(handle)
        writer.writerow(["benchmark_row", "source_shard", "row_in_shard", "source_identity", "source_label", "width", "height", "original_rgb_sha256", "cached_rgb_sha256"])
        for shard_number in [*range(13), 86, 87, 88]:
            name = f"data/train-{shard_number:05d}-of-00310.parquet"
            entry, path = entries[name], DEFAULT_DATA / name
            if not path.exists() or not verify(path, entry):
                raise ValueError(f"Benchmark needs this fully verified original training shard: {name}")
            parquet = pq.ParquetFile(path)
            label_names(parquet)
            row_number = 0
            for batch in parquet.iter_batches(batch_size=128, columns=["image", "label"], use_threads=False):
                selected = []
                for row in batch.to_pylist():
                    label = int(row["label"])
                    use = False
                    if shard_number < 13 and label not in CAT_CLASSES and negatives < 50944:
                        use = True; negatives += 1
                    if shard_number >= 86 and label in CAT_CLASSES and counts[label] < quotas[label]:
                        use = True; counts[label] += 1
                    if use:
                        selected.append((row_number, row))
                    row_number += 1
                for (local, row), decoded in zip(selected, pool.map(decode_original, (r["image"] for _, r in selected)), strict=True):
                    image, digest, original_digest, dims, identity = decoded
                    pixels[offset], labels[offset], dimensions[offset] = image, row["label"], dims
                    writer.writerow([offset, name, local, identity.decode(), row["label"], *dims.tolist(), original_digest.tobytes().hex(), digest.tobytes().hex()])
                    offset += 1
            sources.append({"path": name, "sha256": entry["lfs"]["oid"], "rows": parquet.metadata.num_rows})
            pixels.flush(); labels.flush(); dimensions.flush()
            print(f"Benchmark originals prepared: {offset:,}/51,200", flush=True)
    if offset != 51200 or negatives != 50944 or counts != quotas:
        raise ValueError("Benchmark original-image class quotas differ")
    nonsquare = int((dimensions[:, 0] != dimensions[:, 1]).sum())
    del pixels, labels, dimensions
    report = {"dataset": DATASET, "revision": REVISION, "preprocessing_spec": full_frame_spec(),
              "images": 51200, "cats": 256, "negatives": 50944, "cat_breed_counts": counts,
              "nonsquare_source_images": nonsquare, "sources": sources,
              "cache_files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in cache.glob("*.npy")},
              "manifest_sha256": sha256(output / "source-manifest.csv"),
              "scope": "Hardware-only pilot from verified official TRAIN shards. No official validation/test split or quality scoring/checkpoint selection; the pilot can include photos from the separate training-derived internal validation reserve. Models/updates used by benchmark are discarded; repeats are presentations of this pilot, not additional unique images."}
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"pilot_ready": True, "images": offset, "cats": sum(counts.values()), "nonsquare": nonsquare}), flush=True)


if __name__ == "__main__":
    with keep_windows_awake():
        main()
