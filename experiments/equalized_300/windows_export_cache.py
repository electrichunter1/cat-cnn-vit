"""Export the exact train/tune cache used by the published long-horizon study."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

FOLDS_HASH = "3c5490552bb1da3904f9c17a384e201d0ec53e7a5811541e9066e86d399f7d9f"
FOLD_COUNTS = {"train_5000": 5000, "train_10000": 10000, "train_19994": 19994, "tune": 5996}
CHUNK = 128


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(path):
    return {"sha256": sha(path), "bytes": path.stat().st_size}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export(original_repo, destination):
    original = original_repo / "work/subset-search-20261029"
    long_run = original_repo / "work/long-horizon-vit-20261029"
    folds_path = original_repo / "work/efficientnet-data-scaling-20261029/folds.npz"
    historical_ready = long_run / "data-ready.json"
    subset_ready = original / "data-ready.json"
    historical = json.loads(historical_ready.read_text(encoding="utf-8"))
    subset = json.loads(subset_ready.read_text(encoding="utf-8"))
    require(historical["complete"] and subset["complete"], "Original source cache is incomplete")
    require(historical["folds_sha256"] == sha(folds_path) == FOLDS_HASH, "Wrong fold bytes")

    source_names = ["selected-ids.npy", "selected-source-labels.npy", "cache/224-bicubic.npy", "folds.npz"]
    source_metadata = {}
    for name in [*source_names, "data-ready.json", "prepare.py"]:
        path = original / name
        metadata = describe(path)
        require(metadata["sha256"] == historical["frozen_files"][path.relative_to(original_repo).as_posix()],
                f"Original file differs from the long-run binding: {name}")
        source_metadata[name] = metadata
    ids = np.load(original / source_names[0], mmap_mode="r", allow_pickle=False)
    labels = np.load(original / source_names[1], mmap_mode="r", allow_pickle=False)
    pixels = np.load(original / source_names[2], mmap_mode="r", allow_pickle=False)
    require(ids.dtype == labels.dtype == np.int64 and ids.ndim == 1 and labels.shape == ids.shape
            and np.all(ids[1:] > ids[:-1]) and np.all((labels >= 0) & (labels < 1000)),
            "Invalid source ID or label array")
    require(pixels.shape == (len(ids), 3, 224, 224) and pixels.dtype == np.uint8, "Invalid cache array")
    with np.load(folds_path, allow_pickle=False) as archive:
        folds = {key: archive[key] for key in archive.files}
    require(folds.keys() == FOLD_COUNTS.keys(), "Unexpected folds")
    for key, count in FOLD_COUNTS.items():
        rows = folds[key]
        require(rows.dtype == np.int64 and rows.shape == (count,) and len(np.unique(rows)) == count,
                f"Invalid fold: {key}")
    require(np.all(np.isin(folds["train_5000"], folds["train_10000"]))
            and np.all(np.isin(folds["train_10000"], folds["train_19994"])), "Training folds must be nested")
    raw_ids = np.union1d(folds["train_19994"], folds["tune"])
    require(len(raw_ids) == 25990, "Training and tuning folds overlap")
    with np.load(original / "folds.npz", allow_pickle=False) as old:
        require(np.array_equal(old["tune"], folds["tune"]), "Tuning order differs from original")
        require(np.all(np.isin(folds["train_19994"], old["train"])), "Unexpected training members")
        require(len(np.intersect1d(old["confirm"], raw_ids)) == 0, "Confirmation rows in export")
    loc = np.searchsorted(ids, raw_ids)
    require(np.all(loc < len(ids)) and np.array_equal(ids[loc], raw_ids), "Incomplete ID join")

    destination.parent.mkdir(parents=True, exist_ok=True)
    require(not destination.exists(), "An export already exists")
    stage = Path(tempfile.mkdtemp(prefix="transfer-staging-", dir=destination.parent))
    np.save(stage / "raw_ids.npy", raw_ids, allow_pickle=False)
    np.save(stage / "source_labels.npy", labels[loc], allow_pickle=False)
    shutil.copyfile(folds_path, stage / "folds.npz")
    mapped = np.lib.format.open_memmap(stage / "images.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(loc), 3, 224, 224))
    for first in range(0, len(loc), CHUNK):
        block = slice(first, first + CHUNK)
        mapped[block] = pixels[loc[block]]
    mapped.flush()
    del mapped

    verified = np.load(stage / "images.npy", mmap_mode="r", allow_pickle=False)
    for first in range(0, len(loc), CHUNK):
        block = slice(first, first + CHUNK)
        require(np.array_equal(verified[block], pixels[loc[block]]), f"Pixel round trip failed at {first}")
    files = {"images.npy": {**describe(stage / "images.npy"), "shape": list(verified.shape),
                            "dtype": str(verified.dtype)}, "folds.npz": describe(stage / "folds.npz")}
    del verified
    require(files["folds.npz"]["sha256"] == FOLDS_HASH, "Folds changed during export")
    files["folds.npz"]["arrays"] = {
        name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in folds.items()
    }
    for name, expected in [("raw_ids.npy", raw_ids), ("source_labels.npy", labels[loc])]:
        array = np.load(stage / name, allow_pickle=False)
        require(np.array_equal(array, expected), f"Round trip failed for {name}")
        files[name] = {**describe(stage / name), "shape": list(array.shape), "dtype": str(array.dtype)}

    receipt = {
        "schema": "equalized-300-portable-cache-v1",
        "complete": True,
        "files": files,
        "train_rows": 19994,
        "tune_rows": 5996,
        "confirmation_rows": 0,
        "order": "ascending original ImageNet TRAIN row ID",
        "preprocessing": {
            "layout": "NCHW",
            "size": 224,
            "interpolation": "bicubic",
            "method": "EXIF-oriented RGB whole-photo centered aspect-fit letterbox",
            "padding_rgb": [124, 116, 104],
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
        },
        "historical_long_horizon_data_ready": describe(historical_ready),
        "historical_subset_files": source_metadata,
        "original_source_shards": subset["original_sources"],
        "verification": "Pinned source hashes, exact source-ID join, fold membership, all pixels compared after reopen",
    }
    (stage / "receipt.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
    os.rename(stage, destination)
    print(json.dumps({"path": str(destination), "receipt": describe(destination / "receipt.json"), "files": files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_repo", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.original_repo.resolve(), args.destination.resolve())
