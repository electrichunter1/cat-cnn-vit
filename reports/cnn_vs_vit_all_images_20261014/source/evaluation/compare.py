"""Compare two completed, equally configured runs using their saved test scores.

This script never trains a model or runs inference. It checks the exact image
lists, recomputes the reported metrics, and creates a readable comparison table.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.metrics import binary_roc_auc
from training.train import classification_metrics


def read_verified_run(run_folder):
    """Read a training run and its test/ outputs, verifying the saved evidence."""
    config = json.loads((run_folder / "config.json").read_text())
    metrics = json.loads((run_folder / "test/metrics.json").read_text())
    history = [json.loads(line) for line in (run_folder / "history.jsonl").read_text().splitlines()]
    if metrics["split"] != "test" or len(history) != config["epochs"]:
        raise ValueError("Expected a completed run evaluated on the test split")
    selected_epoch = max(history, key=lambda row: row["validation"]["balanced_accuracy"])["epoch"]
    if metrics["checkpoint_epoch"] != selected_epoch:
        raise ValueError("Test checkpoint was not selected by validation balanced accuracy")
    rows = list(csv.DictReader((run_folder / "test/predictions.csv").open()))
    manifest = list(csv.DictReader((run_folder / "test/manifest.csv").open()))
    if [(r["path"], r["target"]) for r in rows] != [(r["path"], r["target"]) for r in manifest]:
        raise ValueError("Prediction rows differ from the test manifest")
    if len(rows) != metrics["images"]:
        raise ValueError("Recorded test image count differs from saved predictions")
    targets = np.array([int(r["target"]) for r in rows])
    predictions = np.array([int(r["prediction"]) for r in rows])
    scores = np.array([float(r["cat_score"]) for r in rows])
    confusion = torch.tensor(np.bincount(2 * targets + predictions, minlength=4).reshape(2, 2))
    recomputed = {**classification_metrics(confusion), "roc_auc": binary_roc_auc(targets, scores)}
    for name, value in recomputed.items():
        if not np.allclose(value, metrics[name], rtol=0, atol=1e-12):
            raise ValueError(f"Saved {name} does not match the per-image predictions")
    manifests = {}
    for split, filename in (("train", "train_manifest.csv"), ("validation", "validation_manifest.csv"),
                            ("test", "test/manifest.csv")):
        path = run_folder / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = metrics["manifest_sha256"] if split == "test" else config[f"{split}_manifest_sha256"]
        if digest != expected:
            raise ValueError(f"{split} manifest changed after the run")
        manifests[split] = digest
    # Every epoch makes one pass over these same unique training images.
    return {"model": config["model"], "run": str(run_folder.resolve()), "config": config,
            "test": metrics, "manifest_sha256": manifests,
            "training_image_presentations": config["train"]["total"] * config["epochs"],
            "selected_checkpoint_image_presentations": config["train"]["total"] * selected_epoch,
            "optimizer_updates": ((config["train"]["total"] + config["batch_size"] - 1)
                                  // config["batch_size"]) * config["epochs"],
            "train_seconds": sum(r["train_seconds"] for r in history),
            "validation_seconds": sum(r["validation_seconds"] for r in history),
            "train_and_validation_seconds": sum(r["seconds"] for r in history),
            "predictions_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cnn_run", type=Path)
    parser.add_argument("vit_run", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New report folder")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output folder to preserve previous reports")
    runs = [read_verified_run(args.cnn_run), read_verified_run(args.vit_run)]
    if [r["model"] for r in runs] != ["cnn", "vit"]:
        raise ValueError("Pass the CNN run first, then the ViT run")
    if runs[0]["manifest_sha256"] != runs[1]["manifest_sha256"]:
        raise ValueError("The models did not use identical train, validation and test files")
    shared_keys = ("epochs", "batch_size", "image_size", "lr", "weight_decay", "seed", "num_workers")
    if any(runs[0]["config"][key] != runs[1]["config"][key] for key in shared_keys):
        raise ValueError("Training settings differ; this report expects the same recipe")
    config = runs[0]["config"]
    counts = runs[0]["test"]["dataset"]["class_counts"]
    baseline = classification_metrics(torch.tensor([[0, counts["not_cat"]], [0, counts["cat"]]]))
    baseline["roc_auc"] = 0.5  # A constant score cannot rank cats above non-cats.
    result = {"shared_settings": {k: config[k] for k in shared_keys},
              "identical_manifests": True, "runs": runs, "always_cat_baseline": baseline}
    args.output.mkdir(parents=True)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    names = ("accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc", "cat_recall", "not_cat_recall")
    with (args.output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "training_images", "test_images", *names])
        writer.writeheader()
        for run in runs:
            writer.writerow({"model": run["model"], "training_images": run["config"]["train"]["total"],
                             "test_images": run["test"]["images"], **{k: run["test"][k] for k in names}})
        writer.writerow({"model": "always_cat", "training_images": 0, "test_images": sum(counts.values()),
                         **{k: baseline[k] for k in names}})

    # Markdown keeps the result easy to read in the project and copy for a seminar.
    training_count = config["train"]["total"]
    train_counts = config["train"]["class_counts"]
    balance_note = ("The training subset is balanced" if train_counts["cat"] == train_counts["not_cat"]
                    else "The training class counts are shown above; inverse-frequency loss weights account for the imbalance")
    lines = [f"# CNN vs ViT: {training_count:,}-image comparison", "", "**DATA**", "",
             "Both models use the exact same image files in each split:", "",
             "| Split | Cats | Non-cats | Unique images |", "| --- | ---: | ---: | ---: |"]
    for label, summary in (("Train", config["train"]), ("Validation", config["validation"]),
                           ("Test", runs[0]["test"]["dataset"])):
        c = summary["class_counts"]
        lines.append(f"| {label} | {c['cat']:,} | {c['not_cat']:,} | {summary['total']:,} |")
    lines += ["", "Training and testing use separate official splits. No test images train the models.",
              balance_note + "; validation and test preserve their original class proportions.",
              "The downloaded training collection remains incomplete; this pilot samples only available files.",
              "", "**TRAIN**", "",
              f"Random initialization; {config['epochs']} epochs; seed {config['seed']}; "
              f"{config['image_size']} × {config['image_size']} RGB images; batch size {config['batch_size']}; "
              f"AdamW, learning rate {config['lr']}, weight decay {config['weight_decay']}.",
              "Both use the same resize, normalization, flip/color augmentation, loss, and update budget.",
              "The saved checkpoint is the epoch with the highest validation balanced accuracy; ties keep the earliest.",
              "No hyperparameters or thresholds were chosen using test scores.", "",
              "| Model | Parameters | Full-run image presentations | Full-run updates | Selected epoch | Train time | Validation time | Test time |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in runs:
        lines.append(f"| {r['model'].upper()} | {r['config']['parameters']:,} | "
                     f"{r['training_image_presentations']:,} | {r['optimizer_updates']} | "
                     f"{r['test']['checkpoint_epoch']} | {r['train_seconds']:.1f} s | "
                     f"{r['validation_seconds']:.1f} s | {r['test']['evaluation_seconds']:.1f} s |")
    lines += ["", "Times were measured locally on Apple MPS. They include loading images and computing metrics; "
              "they exclude initial dataset/model setup and checkpoint writes. They are practical elapsed times, "
              "not an isolated GPU speed benchmark. Repeated image presentations are not new unique images.",
              "", "**TEST RESULTS**", "",
              "| Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, m in [(r["model"].upper(), r["test"]) for r in runs] + [("Always predict cat", baseline)]:
        lines.append(f"| {name} | {m['accuracy']:.2%} | {m['balanced_accuracy']:.2%} | "
                     f"{m['cat_f1']:.4f} | {m['macro_f1']:.4f} | {m['roc_auc']:.4f} |")
    lines += ["", "Accuracy is the fraction of images classified correctly. Balanced accuracy averages the "
              "recall for cats and non-cats equally. Cat F1 combines cat precision and recall; macro F1 averages "
              "the two classes' F1 scores. ROC AUC measures how well cat scores rank cats above non-cats: "
              "0.5 is chance ranking, 1.0 is perfect ranking. The decision rule for accuracy/F1 is argmax "
              "over the two output scores (exact ties choose non-cat).", "",
              "The always-cat row shows why high raw accuracy or cat F1 alone can be misleading on this test set.",
              "", "**MISTAKES**", "",
              "| Model | Non-cat → non-cat (TN) | Non-cat → cat (FP) | Cat → non-cat (FN) | Cat → cat (TP) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for r in runs:
        (tn, fp), (fn, tp) = r["test"]["confusion_matrix"]
        lines.append(f"| {r['model'].upper()} | {tn} | {fp} | {fn} | {tp} |")
    lines += ["", "**WHAT THIS COMPARISON CAN TELL US**", "",
              "This is one experiment with one seed, not a general ranking of CNNs and transformers. "
              f"There are {training_count:,} unique training examples, and the ViT has about "
              f"{runs[1]['config']['parameters'] / runs[0]['config']['parameters']:.1f} times as many parameters. "
              "The same training recipe is a controlled starting point, but it may suit the architectures differently. "
              "The fixed test set permits comparisons across sizes but still has sampling uncertainty. "
              "Additional seeds and validation-based tuning would be needed before making stronger claims.",
              "", "**USEFUL FILES / INFERENCE**", "",
              "- Each run folder contains `best.pt` (selected model), `last.pt`, `config.json`, training/validation "
              "manifests, and `history.jsonl`.",
              "- Each run's `test/` folder contains `metrics.json`, the exact `manifest.csv`, and "
              "`predictions.csv` with a score and label for every test image.",
              "- `comparison.json` and `comparison.csv` retain unrounded results beside this report.",
              "- Saved predictions were used to independently recompute metrics; image manifest hashes match "
              "between models for all three splits.", ""]
    for r in runs:
        lines += [f"{r['model'].upper()} checkpoint: `{r['run']}/best.pt`", ""]
    (args.output / "comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
