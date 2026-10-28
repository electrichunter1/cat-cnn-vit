"""Render actual paired source/cropped/full-frame inputs without model scoring."""
import csv
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from data.full_frame import FullFrameResize, full_frame_spec, letterbox_geometry
from data.imagenet_fullframe_source import DEFAULT_DATA


def main():
    pilot = DEFAULT_DATA / "benchmark-51200"
    with (pilot / "source-manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if int(r["source_label"]) in (281, 282, 283, 284, 285)]
    chosen = max(rows, key=lambda r: max(int(r["width"]) / int(r["height"]), int(r["height"]) / int(r["width"])))
    source = pq.ParquetFile(DEFAULT_DATA / chosen["source_shard"])
    local, group = int(chosen["row_in_shard"]), 0
    while local >= source.metadata.row_group(group).num_rows:
        local -= source.metadata.row_group(group).num_rows; group += 1
    item = source.read_row_group(group, columns=["image", "label"]).slice(local, 1).to_pylist()[0]
    if item["image"]["path"] != chosen["source_identity"] or item["label"] != int(chosen["source_label"]):
        raise ValueError("Original source identity replay differs")
    with Image.open(io.BytesIO(item["image"]["bytes"])) as photo:
        original = ImageOps.exif_transpose(photo).convert("RGB")
    full = FullFrameResize()(original)
    pilot_pixels = np.load(pilot / "cache/train-images.npy", mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(np.array(full).transpose(2, 0, 1), pilot_pixels[int(chosen["benchmark_row"])])
    old = Path("data/external/imagenet128")
    audit = json.loads((old / "cache/cache-audit.json").read_text())
    old_index = None
    # Cat source labels are sorted in this mirror, but match exact filenames;
    # never infer correspondence from the label or numerical row alone.
    for shard in audit["splits"]["train"]["shards"]:
        parquet = pq.ParquetFile(old / shard["path"])
        offset = shard["global_start"]
        for batch in parquet.iter_batches(batch_size=1024, columns=["image.path", "label"]):
            for index, row in enumerate(batch.to_pylist()):
                if row["image"]["path"] == chosen["source_identity"]:
                    if row["label"] != int(chosen["source_label"]): raise ValueError("Paired source label differs")
                    old_index = offset + index; break
            if old_index is not None: break
            offset += len(batch)
        if old_index is not None: break
    if old_index is None: raise ValueError("Exact old-mirror source identity not found")
    cropped = np.load(old / "cache/train-images.npy", mmap_mode="r", allow_pickle=False)[old_index].transpose(1, 2, 0)
    output = Path("reports/fullframe_imagenet_20261028/figures")
    output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), facecolor="white")
    for ax, image, title in zip(axes, (original, cropped, full),
                               (f"Source photo: {original.width} × {original.height}", "Previous source: center crop", "New input: whole photo + padding")):
        ax.imshow(image); ax.set_title(title, fontsize=12, pad=12); ax.axis("off")
    fig.tight_layout(pad=2); fig.savefig(output / "fullframe-input-comparison.png", dpi=170); plt.close(fig)
    full.save(output / "fullframe-example128.png")
    result = {"source_identity": chosen["source_identity"], "source_label": int(chosen["source_label"]),
              "original_shard": chosen["source_shard"], "original_row_in_shard": int(chosen["row_in_shard"]),
              "benchmark_row": int(chosen["benchmark_row"]), "old_cropped_cache_row": old_index,
              "same_source_filename_and_label_verified": True, "new_pixels_match_benchmark_cache": True,
              "geometry": letterbox_geometry(*original.size), "preprocessing_spec": full_frame_spec(),
              "scope": "Illustration of actual input framing only. No model prediction, heatmap or quality claim."}
    (output / "fullframe-input-comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
