"""Verify both published galleries and render a common occlusion paper figure."""

import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analyze import LABELS, require
from .data import read, save, sha
from .explain import REPLAY_ATOL
from .inventory import grid
from .models import ARCHITECTURES
from .worker import ROOT


def cat_score(logits):
    shifted = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp[..., 1] / exp.sum(axis=-1)


def load_gallery(directory, sample):
    """Check public numeric arrays against the frozen sample and export hashes."""
    sample_path = directory.parent / "explanation-sample.json"
    index = read(directory / "index.json")
    require(index["sample_sha256"] == sha(sample_path)
            and index["checkpoint_sets"] == len(index["items"]), "Gallery index differs")
    expected_ids = [r["raw_id"] for r in sample["examples"]]
    expected_labels = [r["source_label"] for r in sample["examples"]]
    expected_bounds = [r["content_bounds_xyxy"] for r in sample["examples"]]
    photos_path = directory / "prepared-photos.npz"
    with np.load(photos_path, allow_pickle=False) as arrays:
        photos = arrays["prepared_uint8_nchw"].copy()
        require(arrays["raw_ids"].tolist() == expected_ids
                and arrays["content_bounds_xyxy"].tolist() == expected_bounds,
                "Prepared photos differ from the sample")
    require(photos.dtype == np.uint8 and photos.shape == (16, 3, 224, 224), "Prepared photo shape differs")
    import hashlib
    require([hashlib.sha256(p.tobytes()).hexdigest() for p in photos]
            == [r["prepared_sha256"] for r in sample["examples"]], "Prepared pixel hashes differ")
    records = []
    for item in index["items"]:
        binding_path = directory / item["binding"]
        require(sha(binding_path) == item["binding_sha256"], "Gallery binding hash differs")
        binding = read(binding_path)
        receipt = binding["receipt"]
        require(receipt["complete"] and receipt["sample_sha256"] == index["sample_sha256"]
                and receipt["run"] == item["run"] and receipt["checkpoint_kind"] == item["kind"]
                and receipt["epoch"] == item["epoch"], "Checkpoint identity differs")
        replay = receipt["full_replay"]
        require(replay["rows"] == 5996 and replay["argmax_disagreements"] == 0
                and 0 <= replay["max_logit_error"] <= REPLAY_ATOL
                and 0 <= replay["max_score_error"] <= 1e-5, "Full checkpoint replay differs")
        precision = receipt["sample_logits_parity"]
        require(len(precision) == 16 and receipt["raw_ids"] == expected_ids,
                "Explanation parity rows differ from the sample")
        for proof in precision:
            for key in ("batch_shape_parity", "instrumentation_parity"):
                require(proof[key]["argmax_disagreements"] == 0
                        and 0 <= proof[key]["max_logit_error"] <= REPLAY_ATOL,
                        "Explanation execution differs from the replay")
            if "singleton_max_logit_error" in proof:
                require(np.isfinite(proof["singleton_max_logit_error"])
                        and proof["singleton_max_logit_error"] > REPLAY_ATOL
                        and proof["singleton_argmax_disagreements"] == 0
                        and proof["explanation_batch_size"] in (44, 64)
                        and 0 <= proof["explanation_batch_row"] < proof["explanation_batch_size"],
                        "Canonical explanation batch receipt is invalid")
        require(sha(directory / item["jpeg"]) == binding["gallery_jpeg_sha256"]
                and sha(directory / item["maps"]) == binding["compact_maps_sha256"]
                and sha(photos_path) == binding["shared_pixels_sha256"], "Exported gallery bytes differ")
        with Image.open(directory / item["jpeg"]) as image:
            image.load()
            require(image.width >= 800 and image.height >= 800, "Gallery image has unexpected dimensions")
        with np.load(directory / item["maps"], allow_pickle=False) as arrays:
            maps = {k: arrays[k].copy() for k in arrays.files}
        require(maps["raw_ids"].tolist() == expected_ids
                and maps["source_labels"].tolist() == expected_labels
                and maps["content_bounds_xyxy"].tolist() == expected_bounds,
                "Map example rows differ")
        for key in ("logits", "occluded_logits", "occlusion_delta_p_cat", "model_specific_map", "score_cat"):
            require(maps[key].dtype == np.float32 and np.isfinite(maps[key]).all(), f"Invalid map array {key}")
        require(maps["logits"].shape == (16, 2) and maps["occluded_logits"].shape == (16, 14, 14, 2)
                and maps["occlusion_delta_p_cat"].shape == (16, 14, 14)
                and maps["predictions"].tolist() == maps["logits"].argmax(1).tolist(), "Map shape or decisions differ")
        scores = cat_score(maps["logits"])
        delta = scores[:, None, None] - cat_score(maps["occluded_logits"])
        require(np.allclose(scores, maps["score_cat"], rtol=0, atol=1e-6)
                and np.allclose(delta, maps["occlusion_delta_p_cat"], rtol=0, atol=1e-6), "Signed occlusion cannot be reconstructed")
        records.append({"item": item, "binding": binding, "maps": maps, "directory": directory})
    return photos, records


def render_common(photos, records, sample, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    indices = [next(i for i, row in enumerate(sample["examples"]) if row["stratum"] == group)
               for group in ("cat", "dog", "other")]
    selected = {r["binding"]["receipt"]["architecture"]: r for r in records
                if r["item"]["kind"] == "epoch_300"
                and r["item"]["run"].endswith("_n19994_seed42_long300")}
    require(set(selected) == set(ARCHITECTURES), "Paper figure needs all nine largest-subset seed-42 endpoints")
    cmap = LinearSegmentedColormap.from_list("signed_occlusion", ["#315ba4", "#f5f7f9", "#ab253e"])
    fig, axes = plt.subplots(10, 3, figsize=(8.2, 18))
    for column, index in enumerate(indices):
        example = sample["examples"][index]
        axes[0, column].imshow(photos[index].transpose(1, 2, 0))
        axes[0, column].set_title(f"Source {example['stratum']} label · ID {example['raw_id']}", fontsize=8)
        x1, y1, x2, y2 = example["content_bounds_xyxy"]
        axes[0, column].add_patch(plt.Rectangle((x1 - .5, y1 - .5), x2 - x1, y2 - y1,
                                               fill=False, edgecolor="#23e6d2", lw=.6))
        for row, architecture in enumerate(ARCHITECTURES, start=1):
            ax = axes[row, column]
            maps = selected[architecture]["maps"]
            signal = maps["occlusion_delta_p_cat"][index]
            ratio = np.arcsinh(np.clip(signal, -.25, .25) / .01) / np.arcsinh(25.)
            ax.imshow(photos[index].transpose(1, 2, 0))
            ax.imshow(ratio, extent=(-.5, 223.5, 223.5, -.5), cmap=cmap, vmin=-1, vmax=1,
                      interpolation="nearest", alpha=np.sqrt(np.abs(ratio)) * .8)
            x1, y1, x2, y2 = example["content_bounds_xyxy"]
            ax.add_patch(plt.Rectangle((x1 - .5, y1 - .5), x2 - x1, y2 - y1,
                                       fill=False, edgecolor="#23e6d2", lw=.6))
            prediction = "cat" if maps["predictions"][index] else "non-cat"
            ax.set_title(f"{prediction} · cat score {maps['score_cat'][index]:.4g}", fontsize=8)
            if column == 0:
                ax.set_ylabel(LABELS[architecture], fontsize=8, labelpad=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("Prepared input", fontsize=8, labelpad=10)
    fig.subplots_adjust(left=.19, right=.98, top=.96, bottom=.06, hspace=.34, wspace=.08)
    fig.suptitle("Matched signed occlusion · 19,994 photos · seed 42 · epoch 300", fontsize=11)
    cax = fig.add_axes([.30, .035, .55, .008])
    colorbar = fig.colorbar(ScalarMappable(norm=Normalize(-1, 1), cmap=cmap), cax=cax, orientation="horizontal")
    colorbar.set_ticks([-1, 0, 1], labels=["−0.25", "0", "+0.25"])
    colorbar.set_label("Original minus masked cat score · shared nonlinear color scale", fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"matched_occlusion.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def contact_sheets(records, output):
    """Preserve a full-inventory visual overview for the final inspection."""
    font = ImageFont.load_default(size=12)
    paths = []
    for start in range(0, len(records), 12):
        canvas = Image.new("RGB", (1020, 4 * 675), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, record in enumerate(records[start:start + 12]):
            item = record["item"]
            x, y = offset % 3 * 340, offset // 3 * 675
            with Image.open(record["directory"] / item["jpeg"]) as image:
                image.thumbnail((330, 630))
                canvas.paste(image, (x, y + 35))
            draw.text((x + 3, y + 3), item["run"], font=font, fill="black")
            draw.text((x + 3, y + 18), item["kind"], font=font, fill="black")
        path = output / f"contact-{start // 12 + 1:02d}.jpg"
        canvas.save(path, quality=92)
        paths.append(path.name)
    return paths


def run(args):
    report = args.report.resolve()
    sample = read(report / "explanation-sample.json")
    payload = read(report / "analysis/results.json")
    require(payload["complete"] and len(payload["runs"]) == 54, "Combined metric analysis is incomplete")
    windows_photos, windows = load_gallery(report / "windows-gallery", sample)
    mac_photos, mac = load_gallery(report / "mac-gallery", sample)
    require(np.array_equal(windows_photos, mac_photos), "The hosts used different prepared photos")
    records = sorted(windows + mac, key=lambda r: (r["item"]["run"], r["item"]["kind"]))
    expected = {(cfg["name"], kind) for cfg in grid() for kind in ("selected_best", "epoch_300")}
    actual = [(r["item"]["run"], r["item"]["kind"]) for r in records]
    require(len(actual) == 108 and set(actual) == expected, "Checkpoint explanation coverage is incomplete or duplicated")
    run_lookup = {r["name"]: r for r in payload["runs"]}
    diagnostics, coverage = [], []
    for record in records:
        item, receipt, maps = record["item"], record["binding"]["receipt"], record["maps"]
        result = run_lookup[item["run"]]
        checkpoint = result["best_checkpoint_sha256"] if item["kind"] == "selected_best" else result["epoch300_checkpoint_sha256"]
        require(receipt["result_sha256"] == result["result_sha256"]
                and receipt["checkpoint_sha256"] == checkpoint, "Gallery does not bind the analyzed run/checkpoint")
        coverage.append({"run": item["run"], "kind": item["kind"], "epoch": item["epoch"],
                         "checkpoint_sha256": checkpoint, "binding_sha256": item["binding_sha256"],
                         "gallery": record["directory"].name, "jpeg": item["jpeg"]})
        for index, example in enumerate(sample["examples"]):
            delta = maps["occlusion_delta_p_cat"][index]
            score = float(maps["score_cat"][index])
            diagnostics.append({"run": item["run"], "kind": item["kind"], "raw_id": example["raw_id"],
                                "source_label": example["source_label"], "cat_score": score,
                                "prediction": int(maps["predictions"][index]), "delta_min": float(delta.min()),
                                "delta_max": float(delta.max()), "delta_range": float(np.ptp(delta)),
                                "canonical_batch_fallback": "singleton_max_logit_error" in receipt["sample_logits_parity"][index],
                                "score_within_1e_minus6_of_endpoint": score <= 1e-6 or score >= 1 - 1e-6})
    destination = args.output.resolve()
    require(not destination.exists(), "Use a fresh figure output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".paper-figures-", dir=destination.parent))
    render_common(windows_photos, records, sample, stage)
    sheets = contact_sheets(records, stage)
    with (stage / "occlusion_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    caption = """# Matched occlusion figure

The figure uses all nine models at 19,994 training photos, seed 42, and epoch
300. It shows the first source-cat, dog, and other example in the frozen sample
order. The same prepared inputs and 16 × 16 pixel masking baseline apply to
every row. Red indicates a mask that lowers the cat score. Blue indicates a
mask that raises it. The shared nonlinear color scale clips at ±0.25. Cyan
outlines the photograph's content within the letterboxed input.

The source-cat example, raw ID 361077, carries ImageNet class 282 and visibly
depicts a tiger. This is a concrete annotation
limitation to discuss with the classification task. Cat scores close to zero
or one can also produce visually faint probability-change maps. The CSV gives
the actual score and signed range for every example across all 108 checkpoints.

The corresponding full galleries include all 16 examples and the model-specific
Grad-CAM or class-agnostic attention rollout. This common figure uses signed
occlusion so each row depicts the same measurement.
"""
    (stage / "CAPTION.md").write_text(caption, encoding="utf-8")
    save(stage / "coverage.json", {"numeric_and_image_decode_verification_complete": True,
                                   "checkpoint_sets": 108, "example_panels": 1728,
                                   "canonical_batch_fallback_examples": sum(row["canonical_batch_fallback"] for row in diagnostics),
                                   "replayed_validation_rows": 108 * 5996,
                                   "sample_sha256": sha(report / "explanation-sample.json"),
                                   "analysis_sha256": sha(report / "analysis/results.json"),
                                   "items": coverage, "contact_sheets": sheets,
                                   "visual_review": "Pending human/agent inspection of these actual figures"})
    save(stage / "artifact_manifest.json", {"files_sha256": {p.name: sha(p) for p in sorted(stage.iterdir())}})
    stage.rename(destination)
    print(f"Verified 108 checkpoint sets and wrote {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "reports/equalized_300_20261115")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
