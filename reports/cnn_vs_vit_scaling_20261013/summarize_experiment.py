"""Verify all completed runs and summarize data-size effects and learning curves."""

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.compare import read_verified_run


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    hashes = json.loads((OUT / "source_hashes.json").read_text())
    if any(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h for p, h in hashes.items()):
        raise RuntimeError("Model/pipeline source changed during the experiment")
    results, histories = [], {}
    for n in (100, 1000, 10000):
        for model in ("cnn", "vit"):
            date = "20261007" if n == 100 else "20261013"
            folder = ROOT / "runs" / f"{model}_{n}_images_seed42_{date}"
            result = read_verified_run(folder)
            config, test = result["config"], result["test"]
            history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
            histories[(n, model)] = history
            assert config["train"]["total"] == n
            assert config["epochs"] == 10 and config["batch_size"] == 20
            assert config["seed"] == 42 and config["image_size"] == 128
            assert config["lr"] == 0.0003 and config["weight_decay"] == 0.0001
            assert test["images"] == 1232
            assert result["manifest_sha256"]["test"] == plan["manifest_sha256"]["test"]
            assert result["manifest_sha256"]["validation"] == plan["manifest_sha256"]["validation"]
            if n > 100:
                assert result["manifest_sha256"]["train"] == plan["manifest_sha256"][f"train_{n}"]

            # A second AUC calculation uses all positive-negative pairs rather
            # than the ranking algorithm used by the training/evaluation code.
            rows = list(csv.DictReader((folder / "test/predictions.csv").open()))
            cats = np.array([float(r["cat_score"]) for r in rows if int(r["target"]) == 1])
            noncats = np.array([float(r["cat_score"]) for r in rows if int(r["target"]) == 0])
            differences = cats[:, None] - noncats[None, :]
            auc = float(((differences > 0) + 0.5 * (differences == 0)).mean())
            assert abs(auc - test["roc_auc"]) < 1e-12
            assert all(int(r["prediction"]) == int(float(r["cat_score"]) > 0.5) for r in rows)
            result["pairwise_auc_independently_verified"] = auc
            result["final_epoch_train_balanced_accuracy"] = history[-1]["train"]["balanced_accuracy"]
            result["final_epoch_validation_balanced_accuracy"] = history[-1]["validation"]["balanced_accuracy"]
            result["selected_epoch_validation_balanced_accuracy"] = history[test["checkpoint_epoch"] - 1]["validation"]["balanced_accuracy"]
            results.append(result)
    for n in (100, 1000, 10000):
        pair = [r for r in results if r["config"]["train"]["total"] == n]
        assert pair[0]["manifest_sha256"] == pair[1]["manifest_sha256"]
    (OUT / "scaling_results.json").write_text(json.dumps({"plan": plan, "runs": results}, indent=2) + "\n")
    columns = ["model", "training_images", "cats", "non_cats", "epochs", "updates", "selected_epoch",
               "accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc", "cat_recall",
               "not_cat_recall", "train_seconds", "validation_seconds", "test_seconds"]
    with (OUT / "scaling_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in results:
            c, m = r["config"], r["test"]
            writer.writerow({"model": r["model"], "training_images": c["train"]["total"],
                "cats": c["train"]["class_counts"]["cat"], "non_cats": c["train"]["class_counts"]["not_cat"],
                "epochs": c["epochs"], "updates": r["optimizer_updates"], "selected_epoch": m["checkpoint_epoch"],
                **{k: m[k] for k in ("accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc", "cat_recall", "not_cat_recall")},
                "train_seconds": r["train_seconds"], "validation_seconds": r["validation_seconds"],
                "test_seconds": m["evaluation_seconds"]})

    # Use standard scientific plotting rather than embedding metrics in an image.
    # JSON and CSV beside the plots retain every exact numeric result.
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.titleweight": "bold"})
    colors = {"cnn": "#087F83", "vit": "#7451A8"}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, ("balanced_accuracy", "macro_f1", "roc_auc"),
                                ("Balanced accuracy", "Macro F1", "ROC AUC")):
        for model in ("cnn", "vit"):
            rows = [r for r in results if r["model"] == model]
            xs = [r["config"]["train"]["total"] for r in rows]
            ys = [r["test"][metric] for r in rows]
            ax.plot(xs, ys, marker="o", linewidth=2.2, color=colors[model], label=model.upper())
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 8 if model == "cnn" else -17),
                            textcoords="offset points", ha="center", color=colors[model], fontsize=9)
        baseline = 0.4572687224669604 if metric == "macro_f1" else 0.5
        ax.axhline(baseline, color="#7C8790", linestyle="--", linewidth=1,
                   label="Always-cat baseline" if metric == "macro_f1" else "Chance expectation")
        ax.set(xscale="log", xticks=[100, 1000, 10000], xticklabels=["100", "1,000", "10,000"],
               ylim=(0.3, 1.02), xlabel="Unique training images", title=title)
        ax.grid(axis="y", alpha=0.18)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("CNN vs ViT on the same 1,232 test images", fontsize=16, weight="bold")
    fig.supxlabel("10 epochs • fresh random weights for each run • one seed • unequal model sizes", fontsize=10)
    fig.savefig(OUT / "test_metrics_by_dataset_size.png", dpi=180)
    fig.savefig(OUT / "test_metrics_by_dataset_size.svg")
    plt.close(fig)

    for metric, title, output in (("balanced_accuracy", "Balanced accuracy", "learning_curves"),
                                  ("loss", "Mean cross-entropy loss", "loss_curves")):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for row, n in enumerate((1000, 10000)):
            for col, model in enumerate(("cnn", "vit")):
                ax, history = axes[row, col], histories[(n, model)]
                record = next(r for r in results if r["model"] == model and r["config"]["train"]["total"] == n)
                xs = [h["epoch"] for h in history]
                ax.plot(xs, [h["train"][metric] for h in history], "o-", color=colors[model], label="Training")
                ax.plot(xs, [h["validation"][metric] for h in history], "s--", color="#B56B24", label="Validation")
                ax.axvline(record["test"]["checkpoint_epoch"], color="#54616C", linestyle=":", label="Selected epoch")
                if metric == "balanced_accuracy":
                    ax.axhline(0.5, color="#ADB5BC", linewidth=1)
                    ax.set_ylim(0.25, 1.02)
                ax.set(title=f"{model.upper()} • {n:,} training images", xlabel="Epoch", ylabel=title, xticks=xs)
                ax.grid(alpha=0.18)
                ax.legend(fontsize=9)
        fig.suptitle(f"{title}: training and validation", fontsize=16, weight="bold")
        fig.supxlabel("Training includes augmentation, dropout and changing weights; validation uses fixed weights in evaluation mode.", fontsize=9)
        fig.savefig(OUT / f"{output}.png", dpi=180)
        fig.savefig(OUT / f"{output}.svg")
        plt.close(fig)

    lines = ["# CNN vs ViT: 100, 1,000 and 10,000 training images", "",
        "The 1,000- and 10,000-image runs were trained for this experiment on October 13, 2026. "
        "The 100-image rows are the earlier October 7 baseline. All use the same 416 validation and 1,232 test images.", "",
        "## Test results", "",
        "| Training images | Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC | Selected epoch |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        m = r["test"]
        lines.append(f"| {r['config']['train']['total']:,} | {r['model'].upper()} | {m['accuracy']:.2%} | "
                     f"{m['balanced_accuracy']:.2%} | {m['cat_f1']:.4f} | {m['macro_f1']:.4f} | "
                     f"{m['roc_auc']:.4f} | {m['checkpoint_epoch']} |")
    lines += ["| — | Always cat | 84.25% | 50.00% | 0.9145 | 0.4573 | 0.5000 | — |", "",
        "The test set contains 1,038 cats and 194 non-cats. Balanced accuracy gives both classes equal importance; "
        "macro F1 averages their F1 scores. AUC 0.5 is chance ranking. High accuracy or cat F1 alone can conceal "
        "poor non-cat recognition. Classification uses cat probability > 0.50, with exact ties classified as non-cat.", "",
        "![Test metrics by dataset size](test_metrics_by_dataset_size.png)", "",
        "### Change from the 100-image baseline", "",
        "Positive differences mean higher scores. Balanced-accuracy differences are percentage points, not relative percent changes.", "",
        "| Model | Training images | Balanced-accuracy change | Macro-F1 change | AUC change |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for r in results:
        n = r["config"]["train"]["total"]
        if n == 100:
            continue
        baseline = next(x["test"] for x in results if x["model"] == r["model"] and x["config"]["train"]["total"] == 100)
        m = r["test"]
        lines.append(f"| {r['model'].upper()} | {n:,} | {(m['balanced_accuracy']-baseline['balanced_accuracy'])*100:+.2f} pp | "
                     f"{m['macro_f1']-baseline['macro_f1']:+.4f} | {m['roc_auc']-baseline['roc_auc']:+.4f} |")
    lines += ["", "## Exact training counts and runtime", "",
        "| Training images | Cats / non-cats | Model | Epochs | Total image uses | Weight updates | Train + validation | Test |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        n = r["config"]["train"]["total"]
        lines.append(f"| {n:,} | {n//2:,} / {n//2:,} | {r['model'].upper()} | 10 | {n*10:,} | "
                     f"{r['optimizer_updates']:,} | {r['train_and_validation_seconds']/60:.2f} min | "
                     f"{r['test']['evaluation_seconds']:.2f} s |")
    lines += ["", "Each run starts from fresh random weights. The 10,000-image models do not continue from the "
        "1,000-image checkpoints. The architecture, batch size 20, image size 128, seed 42, AdamW learning rate "
        "0.0003, weight decay 0.0001, two data-loader workers and augmentation recipe stay fixed. "
        "CNN has 93,730 parameters; ViT has 900,482. No gradient boosting or pretrained weights are used.", "",
        "Ten epochs means ten uses of every selected image, with a fresh shuffle and random training augmentation. "
        "At a fixed epoch count, larger datasets also produce more weight updates and use more compute. "
        "This experiment therefore measures scaling data and updates together; it does not isolate data size at fixed compute.", "",
        f"The existing seeded sampler selects {plan['train_1000_10000_id_overlap']:,} shared image IDs between the "
        "1,000- and 10,000-image subsets. The subsets are not perfectly nested. Within each size, CNN and ViT use "
        "identical training images. All selected image files decoded successfully; image IDs and exact file hashes "
        "show no train/validation/test overlap. The broader downloaded collection remains incomplete, but contains "
        "enough images for these exact balanced subsets.", "",
        "Runtime is measured on Apple M4 Max / MPS and includes image loading and metric calculation. "
        "Train/validation times exclude initial setup and checkpoint writes; test times exclude model loading. "
        "These are practical elapsed times, not isolated architecture speed benchmarks.", "",
        "## Validation and possible overfitting", "",
        "After each epoch, the unchanged validation images are scored with no weight updates. The checkpoint with "
        "highest validation balanced accuracy is kept; earliest epoch wins a tie. Only that checkpoint is tested. "
        "Neither settings nor checkpoint selection uses test scores.", "",
        "| Model | Images | Selected epoch | Best validation balanced accuracy | Final training balanced accuracy | Final validation balanced accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        n = r["config"]["train"]["total"]
        if n > 100:
            lines.append(f"| {r['model'].upper()} | {n:,} | {r['test']['checkpoint_epoch']} | "
                         f"{r['selected_epoch_validation_balanced_accuracy']:.2%} | "
                         f"{r['final_epoch_train_balanced_accuracy']:.2%} | {r['final_epoch_validation_balanced_accuracy']:.2%} |")
    lines += ["", "![Training and validation balanced accuracy](learning_curves.png)", "",
        "![Training and validation loss](loss_curves.png)", "",
        "Training metrics are measured during learning with augmentation and dropout; validation metrics use "
        "fixed weights and evaluation transforms. Their difference is useful context, but not a perfectly matched "
        "generalization-gap estimate. A late validation decline while training improves can suggest overfitting; "
        "a single noisy validation peak does not establish it.", "",
        "## Limits and saved files", "",
        "This is one seed per architecture and dataset size, with unequal model sizes and one shared training recipe. "
        "It does not establish a general CNN-versus-ViT ranking. Repeated seeds and architecture-specific tuning "
        "using validation would be needed for stronger conclusions.", "",
        "- `scaling_results.csv` and `scaling_results.json`: all exact results.",
        "- `comparison_1000/` and `comparison_10000/`: pairwise comparisons and confusion matrices.",
        "- `plan.json`, `image_audit.json`, saved manifests and `source/`: fixed settings, selected files and source snapshot.",
        "- Each `runs/<model>_<size>_images_seed42_20261013/` folder: `best.pt`, `last.pt`, settings, per-epoch history, "
        "and `test/` metrics plus a prediction for every test image.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    verification = {"status": "passed", "completed_runs_including_baseline": len(results),
                    "new_runs": 4, "new_training_epochs": 40, "identical_manifests_within_each_size": True,
                    "same_validation_and_test_as_100_image_baseline": True, "source_unchanged": True,
                    "test_metrics_recomputed_from_predictions": True, "auc_independently_checked_by_all_pairs": True,
                    "checkpoints_selected_by_validation_only": True}
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    status = json.loads((OUT / "status.json").read_text())
    status.update(status="complete", verified_at=datetime.now(ZoneInfo("America/New_York")).isoformat(),
                  report=str(OUT / "REPORT.md"), results_csv=str(OUT / "scaling_results.csv"))
    (OUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(verification, indent=2))
    print("\n".join(lines[:19]))


if __name__ == "__main__":
    main()
