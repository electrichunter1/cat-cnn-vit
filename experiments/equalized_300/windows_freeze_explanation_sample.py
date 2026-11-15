"""Freeze a shared, model-blind sample of tuning photos and verify their content bounds."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq

from windows_export_cache import sha

SAMPLE_SEED = 20261115
SAMPLE_COUNTS = {"cat": 6, "dog": 5, "other": 5}


def select(tune_ids, tune_labels):
    cat = (281 <= tune_labels) & (tune_labels <= 285)
    dog = (151 <= tune_labels) & (tune_labels <= 268)
    masks = {"cat": cat, "dog": dog, "other": ~(cat | dog)}
    rng = np.random.Generator(np.random.PCG64(SAMPLE_SEED))
    return {int(row): name for name, count in SAMPLE_COUNTS.items()
            for row in rng.choice(np.sort(tune_ids[masks[name]]), count, replace=False)}


def freeze(root, portable, output):
    if output.exists():
        raise FileExistsError(output)
    sys.path.insert(0, str(root))
    from data.full_frame import FILL_RGB, letterbox_geometry

    manifest = json.loads((portable / "receipt.json").read_text(encoding="utf-8"))
    for name in ["folds.npz", "raw_ids.npy", "source_labels.npy"]:
        if sha(portable / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Changed input: {name}")
    with np.load(portable / "folds.npz", allow_pickle=False) as folds:
        tune = folds["tune"]
    ids = np.load(portable / "raw_ids.npy", allow_pickle=False)
    all_labels = np.load(portable / "source_labels.npy", allow_pickle=False)
    locations = np.searchsorted(ids, tune)
    if len(tune) != 5996 or not np.array_equal(ids[locations], tune):
        raise ValueError("Incomplete tuning membership")
    picks = select(tune, all_labels[locations])
    explicit_order = list(picks)
    source = root / "data/external/imagenet_fullframe"
    audit = source / "cache/train-audit.json"
    shards = json.loads(audit.read_text(encoding="utf-8"))["split"]["shards"]
    original_hashes = np.load(source / "cache/train-source-sha256.npy", mmap_mode="r", allow_pickle=False)
    source_identity = np.load(source / "cache/train-source-identities.npy", mmap_mode="r", allow_pickle=False)
    historical_shards = {row["path"]: row["sha256"] for row in manifest["original_source_shards"]}
    pixels = np.load(portable / "images.npy", mmap_mode="r", allow_pickle=False)
    records = {}
    for shard in shards:
        start = shard["global_start"]
        rows = sorted(row for row in picks if start <= row < start + shard["rows"])
        if not rows:
            continue
        path = source / shard["path"]
        digest = sha(path)
        if digest != shard["sha256"] or digest != historical_shards[shard["path"]]:
            raise ValueError(f"Changed original shard: {path.name}")
        table = pq.ParquetFile(path)
        groups = defaultdict(list)
        offset = start
        for group in range(table.num_row_groups):
            members = table.metadata.row_group(group).num_rows
            groups[group] = [(row, row - offset) for row in rows if offset <= row < offset + members]
            offset += members
        for group, chosen in groups.items():
            if not chosen:
                continue
            selected = table.read_row_group(group, columns=["image", "label"]).take([loc for _, loc in chosen])
            for (row, _), source_row in zip(chosen, selected.to_pylist(), strict=True):
                original = source_row["image"]
                label = source_row["label"]
                if original["path"].encode() != source_identity[row]:
                    raise ValueError(f"Wrong filename: {row}")
                with Image.open(io.BytesIO(original["bytes"])) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
                    raw = np.asarray(image).transpose(2, 0, 1)
                    original_sha = hashlib.sha256(struct.pack("<II", *image.size) + raw.tobytes()).digest()
                    if original_sha != original_hashes[row].tobytes():
                        raise ValueError(f"Wrong original pixels: {row}")
                    geo = letterbox_geometry(*image.size, 224)
                    width, height = geo["resized_width"], geo["resized_height"]
                    left, top = geo["left"], geo["top"]
                    canvas = Image.new("RGB", (224, 224), FILL_RGB)
                    canvas.paste(image.resize((width, height), Image.Resampling.BICUBIC), (left, top))
                    prepared = np.asarray(canvas).transpose(2, 0, 1)
                loc = int(np.searchsorted(ids, row))
                if ids[loc] != row or all_labels[loc] != label or not np.array_equal(pixels[loc], prepared):
                    raise ValueError(f"Wrong cache join for {row}")
                records[row] = {"raw_id": row, "source_label": label, "stratum": picks[row],
                                "source_identity": original["path"], "source_pixel_sha256": original_sha.hex(),
                                "original_wh": list(image.size), "content_bounds_xyxy": [left, top, left + width, top + height],
                                "prepared_sha256": hashlib.sha256(prepared.tobytes()).hexdigest(),
                                "original_shard_sha256": digest}
    if set(records) != set(picks):
        raise ValueError("Incomplete raw-source reconstruction")
    receipt = {
        "schema": "equalized-300-explanation-sample-v1",
        "seed": SAMPLE_SEED,
        "selection": "PCG64, sorted candidate IDs within cat/dog/other, without replacement, before new outcomes",
        "sample_counts": SAMPLE_COUNTS,
        "cache_sha256": manifest["files"]["images.npy"]["sha256"],
        "cache_receipt_sha256": sha(portable / "receipt.json"),
        "folds_sha256": manifest["files"]["folds.npz"]["sha256"],
        "bounds": "x0,y0 inclusive; x1,y1 exclusive, independently reconstructed from EXIF-oriented originals",
        "examples": [records[row] for row in explicit_order],
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_repo", type=Path)
    parser.add_argument("portable_cache", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    freeze(arguments.historical_repo.resolve(), arguments.portable_cache, arguments.output)
