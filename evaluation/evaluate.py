"""Evaluate a trained checkpoint; use test only after choosing a final model."""

# VALIDATE / TEST: use known labels to measure a saved model's predictions.
# Input: a checkpoint (usually best.pt) and --split validation or --split test.
# Output: JSON metrics; optional --output folder saves per-image scores and counts.
# Reading map: main() loads weights -> loads the split -> checks labels -> scores.
# Unlike predict.py, this script needs labeled images to count correct answers.

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

from torch.utils.data import DataLoader

from data.cat_data import build_dataset, dataset_summary, select_manifest, NORMALIZE_MEAN, NORMALIZE_STD
from data.full_frame import checkpoint_preprocessing, full_frame_spec
from training.train import ROOT, choose_device, load_checkpoint, run_epoch, write_manifest
from models.execution import checkpoint_execution


def input_preprocessing_spec(mode, image_size):
    """Describe the transform actually used, including explicit input controls."""
    if mode == "letterbox":
        return full_frame_spec(image_size)
    if mode != "stretch":
        raise ValueError("Unsupported raw-input preprocessing")
    return {"version": "historical_stretch_v1", "mode": mode,
            "canvas_size": image_size, "resize_interpolation": "torchvision Pillow bilinear",
            "orientation": "RGB conversion without EXIF transpose", "crop": False,
            "aspect_ratio_preserved": False,
            "normalization": {"dtype": "float32", "scale": "uint8/255",
                              "mean": list(NORMALIZE_MEAN), "std": list(NORMALIZE_STD)}}


def main():
    # SETTINGS: validation is the default so test remains a deliberate final step.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/assets/downloaded_images")
    parser.add_argument("--manifest", type=Path,
                        help="Replay an exact frozen path,target CSV from this split, including paths from another computer.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--allow-cross-preprocessing", action="store_true")
    parser.add_argument("--input-preprocessing", choices=("letterbox", "stretch"),
                        help="Explicit fixed-checkpoint raw-input control, requires --allow-cross-preprocessing when different")
    parser.add_argument("--output", type=Path, help="New folder for metrics, predictions and exact image list.")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("batch-size must be positive")
    if args.output is not None and args.output.exists():
        parser.error("output folder already exists; choose a new folder to preserve past results")

    # LOAD: the checkpoint supplies both architecture settings and learned weights.
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    # Use the input size the weights were trained with. This rebuilds the chosen
    # split from files available NOW. --manifest restricts it to a frozen list;
    # without that flag the historical/default behavior uses all available files.
    expected_preprocessing = checkpoint_preprocessing(checkpoint)
    preprocessing = args.input_preprocessing or ("stretch" if expected_preprocessing == "source_crop_128" else expected_preprocessing)
    cross_preprocessing = preprocessing != expected_preprocessing
    if cross_preprocessing and not args.allow_cross_preprocessing:
        parser.error("Raw-input preprocessing differs from checkpoint training. Use the original cached source, or explicitly allow this fixed-checkpoint cross-preprocessing control.")
    dataset = build_dataset(args.data_root, args.split, checkpoint["model_config"]["image_size"],
                            preprocessing=preprocessing)
    if args.manifest is not None:
        dataset = select_manifest(dataset, args.manifest)
    # A swapped label map would make correct scores appear to predict the wrong class.
    if dataset.class_to_idx != checkpoint["class_to_idx"]:
        raise ValueError("Checkpoint and dataset class mappings differ.")
    # VALIDATE / TEST: compare predictions with labels, then report aggregate metrics.
    # No optimizer means no gradient updates. Evaluate on validation while making
    # choices; reserve test for the final chosen model to avoid tuning to the test.
    predictions = []
    start = time.monotonic()
    with checkpoint_execution(checkpoint):
        metrics = run_epoch(model, DataLoader(dataset, batch_size=args.batch_size), device,
                            predictions=predictions)
    seconds = time.monotonic() - start
    result = {"split": args.split, "images": len(dataset), **metrics,
              "checkpoint": str(args.checkpoint.resolve()), "checkpoint_epoch": checkpoint["epoch"],
              "model": checkpoint["model_config"]["name"], "device": str(device), "preprocessing": preprocessing,
              "checkpoint_expected_preprocessing": expected_preprocessing,
              "explicit_cross_preprocessing_override": cross_preprocessing,
              "batch_size": args.batch_size, "evaluation_seconds": seconds,
              "preprocessing_spec": input_preprocessing_spec(preprocessing, checkpoint["model_config"]["image_size"]),
              "checkpoint_expected_preprocessing_spec": checkpoint.get("preprocessing_spec"),
              "execution_semantics": checkpoint.get("execution_semantics", "historical default"),
              "timing_scope": "Image loading, transforms, forward passes and metrics; excludes model loading.",
              "dataset": dataset_summary(dataset),
              "decision_rule": "argmax([not_cat, cat]); exact ties choose not_cat",
              "confusion_matrix_order": {"rows": ["not_cat", "cat"], "columns": ["not_cat", "cat"]}}
    if args.manifest is not None:
        result["source_manifest"] = str(args.manifest.resolve())
        result["source_manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
        result["manifest_sha256"] = write_manifest(dataset, args.output / "manifest.csv")
        # Saving scores lets us independently recalculate AUC/F1 later without
        # another model pass, and inspect the actual examples each model missed.
        with (args.output / "predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["path", "target", "prediction", "cat_score"])
            writer.writeheader()
            for (path, target), prediction in zip(dataset.samples, predictions, strict=True):
                if target != prediction["target"]:
                    raise RuntimeError("Prediction order no longer matches dataset order")
                writer.writerow({"path": path, **prediction})
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
