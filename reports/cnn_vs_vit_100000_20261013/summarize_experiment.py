"""Verify saved predictions and compare all four actual training-set sizes."""

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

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
    for path, digest in hashes.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Source changed during the experiment: {path}")
    results, histories = [], {}
    for size in (100, 1000, 10000, 100000):
        for model in ("cnn", "vit"):
            date = "20261007" if size == 100 else "20261013"
            folder = ROOT / "runs" / f"{model}_{size}_images_seed42_{date}"
            result = read_verified_run(folder)
            config, metrics = result["config"], result["test"]
            history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
            histories[(size, model)] = history
            assert config["train"]["total"] == size
            assert config["epochs"] == 10 and config["batch_size"] == 20
            assert config["seed"] == 42 and config["image_size"] == 128
            assert config["lr"] == 0.0003 and config["weight_decay"] == 0.0001
            assert metrics["images"] == 1232
            for split in ("validation", "test"):
                assert result["manifest_sha256"][split] == plan["manifest_sha256"][split]
            if size == 100000:
                assert result["manifest_sha256"]["train"] == plan["manifest_sha256"]["train"]
            with (folder / "test/predictions.csv").open() as file:
                rows = list(csv.DictReader(file))
            cats = np.array([float(r["cat_score"]) for r in rows if int(r["target"]) == 1])
            noncats = np.array([float(r["cat_score"]) for r in rows if int(r["target"]) == 0])
            pairs = cats[:, None] - noncats[None, :]
            auc = float(((pairs > 0) + 0.5 * (pairs == 0)).mean())
            assert abs(auc - metrics["roc_auc"]) < 1e-12
            assert all(int(r["prediction"]) == int(float(r["cat_score"]) > 0.5) for r in rows)
            result["independent_pairwise_auc"] = auc
            results.append(result)
    for size in (100, 1000, 10000, 100000):
        pair = [r for r in results if r["config"]["train"]["total"] == size]
        assert pair[0]["manifest_sha256"] == pair[1]["manifest_sha256"]
    (OUT / "scaling_results.json").write_text(json.dumps({"plan": plan, "runs": results}, indent=2) + "\n")
    fields = ["model", "training_images", "cats", "non_cats", "epochs", "updates", "selected_epoch",
              "accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc", "cat_recall",
              "not_cat_recall", "train_seconds", "validation_seconds", "test_seconds"]
    with (OUT / "scaling_results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for r in results:
            c, m = r["config"], r["test"]
            writer.writerow(dict(model=r["model"], training_images=c["train"]["total"],
                cats=c["train"]["class_counts"]["cat"], non_cats=c["train"]["class_counts"]["not_cat"],
                epochs=c["epochs"], updates=r["optimizer_updates"], selected_epoch=m["checkpoint_epoch"],
                **{k: m[k] for k in ("accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc", "cat_recall", "not_cat_recall")},
                train_seconds=r["train_seconds"], validation_seconds=r["validation_seconds"],
                test_seconds=m["evaluation_seconds"]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = {"cnn": "#087F83", "vit": "#7451A8"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    for ax, metric, title in zip(axes, ("balanced_accuracy", "macro_f1", "roc_auc"),
                                ("Balanced accuracy", "Macro F1", "ROC AUC")):
        for model in ("cnn", "vit"):
            rows = [r for r in results if r["model"] == model]
            xs = [r["config"]["train"]["total"] for r in rows]
            ys = [r["test"][metric] for r in rows]
            ax.plot(xs, ys, "o-", linewidth=2.2, color=colors[model], label=model.upper())
            for x, y in zip(xs, ys):
                other = next(r["test"][metric] for r in results
                             if r["model"] != model and r["config"]["train"]["total"] == x)
                # Place labels outside the pair, including where the curves
                # cross, so a number never appears attached to the other model.
                offset = 8 if y >= other else -18
                ax.annotate(f"{y:.3f}", (x, y), xytext=(0, offset),
                            textcoords="offset points", ha="center", color=colors[model], fontsize=9)
        ax.axhline(0.4572687224669604 if metric == "macro_f1" else 0.5, color="#818B94",
                   linestyle="--", label="Always-cat baseline" if metric == "macro_f1" else "Chance expectation")
        ax.set(xscale="log", xticks=[100, 1000, 10000, 100000], xticklabels=["100", "1k", "10k", "100k"],
               ylim=(0.3, 1.02), xlabel="Unique training images", title=title)
        ax.grid(axis="y", alpha=0.18)
        ax.margins(x=0.08)
        ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("CNN vs ViT: the same 1,232 held-out test images", fontsize=16, weight="bold")
    fig.supxlabel("10 epochs per run • fresh random weights • one seed • 100k uses the recorded near-balanced split", fontsize=10)
    fig.savefig(OUT / "test_metrics_by_dataset_size.png", dpi=180)
    fig.savefig(OUT / "test_metrics_by_dataset_size.svg")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for col, model in enumerate(("cnn", "vit")):
        history = histories[(100000, model)]
        r = next(r for r in results if r["model"] == model and r["config"]["train"]["total"] == 100000)
        for row, metric in enumerate(("balanced_accuracy", "loss")):
            ax = axes[row, col]
            xs = [h["epoch"] for h in history]
            ax.plot(xs, [h["train"][metric] for h in history], "o-", color=colors[model], label="Training")
            ax.plot(xs, [h["validation"][metric] for h in history], "s--", color="#B56B24", label="Validation")
            ax.axvline(r["test"]["checkpoint_epoch"], color="#7C8790", linestyle=":", label="Selected epoch")
            ax.set(title=f"{model.upper()} · 100,000 images", xlabel="Epoch", xticks=xs,
                   ylabel="Balanced accuracy" if metric == "balanced_accuracy" else "Cross-entropy loss")
            if metric == "balanced_accuracy":
                ax.set_ylim(0.25, 1.02)
            ax.grid(alpha=0.18)
            ax.legend(fontsize=9)
    fig.suptitle("Training progress and validation on unseen images", fontsize=16, weight="bold")
    fig.supxlabel("Training includes augmentation and changing weights; validation uses fixed weights. Training loss has class weights.", fontsize=9)
    fig.savefig(OUT / "learning_curves.png", dpi=180)
    fig.savefig(OUT / "learning_curves.svg")
    plt.close(fig)

    counts = plan["datasets"]["train"]["class_counts"]
    lines = ["# CNN versus ViT: 100,000-image experiment", "",
        f"Both models trained from scratch on exactly **100,000 distinct image IDs**: **{counts['cat']:,} cats** "
        f"and **{counts['not_cat']:,} non-cats**. The same frozen list was used for each architecture. "
        "Each completed **10 epochs**, meaning **1,000,000 image uses** and **50,000 weight updates** per model.", "",
        "**One million unique training images was not run.** The original human-verified annotations contain "
        "56,747 cat IDs and 426,035 explicit non-cat IDs: 482,782 training IDs total. Label records are an upper "
        "bound on downloads; some original photos are unavailable. Repeating a photo across epochs does not add "
        "a unique image. See `label_audit.json` for the reconciliation against the source annotation CSV.", "",
        "## Test results", "",
        "| Training images | Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC | Selected epoch |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        m = r["test"]
        lines.append(f"| {r['config']['train']['total']:,} | {r['model'].upper()} | {m['accuracy']:.2%} | "
                     f"{m['balanced_accuracy']:.2%} | {m['cat_f1']:.4f} | {m['macro_f1']:.4f} | "
                     f"{m['roc_auc']:.4f} | {m['checkpoint_epoch']} |")
    lines += ["| — | Always predict cat | 84.25% | 50.00% | 0.9145 | 0.4573 | 0.5000 | — |", "",
        "### Change from 10,000 to 100,000 training images", "",
        "| Model | Balanced-accuracy change | Macro-F1 change | ROC-AUC change |",
        "| --- | ---: | ---: | ---: |"]
    for model in ("cnn", "vit"):
        before = next(r["test"] for r in results if r["model"] == model and r["config"]["train"]["total"] == 10000)
        after = next(r["test"] for r in results if r["model"] == model and r["config"]["train"]["total"] == 100000)
        lines.append(f"| {model.upper()} | {(after['balanced_accuracy'] - before['balanced_accuracy'])*100:+.2f} percentage points | "
                     f"{after['macro_f1'] - before['macro_f1']:+.4f} | {after['roc_auc'] - before['roc_auc']:+.4f} |")
    lines += ["", "These are observed changes from one run per setting. More data does not guarantee a higher "
        "score under a fixed training recipe, and these differences do not establish statistical significance.", "",
        "All runs use **416 validation images** (350 cats / 66 non-cats) and **1,232 test images** "
        "(1,038 cats / 194 non-cats). Because test images are mostly cats, ordinary accuracy and cat F1 can look "
        "high even when a model misses most non-cats. Balanced accuracy averages recall for both classes. "
        "Macro F1 averages their F1 scores. ROC AUC measures how well cat scores rank cats above non-cats; "
        "0.5 is chance ranking. Classification uses cat probability > 0.50; an exact tie means non-cat.", "",
        "![Test metrics across dataset sizes](test_metrics_by_dataset_size.png)", "",
        "## What stayed fixed", "",
        "- **Models:** CNN 93,730 parameters; ViT 900,482. No pretrained weights or gradient boosting.",
        "- **Training:** image size 128×128, batch size 20, AdamW learning rate 0.0003, weight decay 0.0001, "
        "seed 42, two data-loader workers, MPS on Apple M4 Max. The same flip/color augmentation is used.",
        "- **Validation:** after every epoch, predict on the separate validation images without updating weights. "
        "Keep the epoch with the highest validation balanced accuracy; earliest wins a tie.",
        "- **Test:** score that chosen checkpoint once on the original test images. Test scores do not choose "
        "the checkpoint or change this run's settings.", "",
        "## What changed", "",
        "Additional non-cat photos were downloaded using the existing explicit negative labels and official "
        "image URL metadata. Missing cat originals were probed; unavailable URLs and repeated rate limits "
        "prevented reaching exactly 50,000 cats. The actual split above is close to equal. The existing "
        "inverse-frequency cross-entropy weights account for its small class imbalance.", "",
        "A checked CSV freezes the training list before training begins. It rejects changed labels, duplicate "
        "entries, and images outside the official training split. Five targeted data-boundary tests passed. "
        "Full image decoding and SHA-256 checks ran before selection. No exact duplicate files were found "
        "in the audited collection; image IDs remain disjoint across train, validation and test. Near-duplicate images "
        "are not comprehensively detected by exact-file hashes.", "",
        "The larger dataset also gives the optimizer more updates during 10 epochs. This compares a fixed "
        "number of passes through different amounts of data, rather than holding total compute constant. "
        "Each size starts from fresh weights. Subsets across sizes are not required to be nested. "
        "The earlier runs sampled from 6,166 downloaded non-cats; this expansion increased that pool to "
        "51,000. Comparisons across sizes therefore change the available negative-image pool as well as "
        "the sample count and update count. They do not isolate the effect of data quantity alone. "
        "Within the 100,000-image comparison, both architectures use the exact same photographs. "
        "One seed, unequal model sizes, a shared recipe, and the small validation/test sets limit general conclusions.", "",
        "## Runtime and validation", "",
        "| Model | Train + validation | Test | Selected epoch | Best validation balanced accuracy |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for r in results:
        if r["config"]["train"]["total"] != 100000:
            continue
        epoch = r["test"]["checkpoint_epoch"]
        best = histories[(100000, r["model"])][epoch - 1]["validation"]["balanced_accuracy"]
        lines.append(f"| {r['model'].upper()} | {r['train_and_validation_seconds']/60:.2f} min | "
                     f"{r['test']['evaluation_seconds']:.2f} s | {epoch} | {best:.2%} |")
    lines += ["", "Times include data loading and metric calculation; setup and checkpoint writes are excluded. "
        "Training and validation scores use different augmentation/dropout modes, so their difference is not "
        "a perfectly matched estimate of overfitting.", "", "![Training and validation curves](learning_curves.png)", "",
        "## Useful files", "",
        "- `scaling_results.csv` / `.json`: exact metrics for all eight runs (100 through 100,000 images).",
        "- `comparison_100000/`: the new models' scores, counts, and confusion matrices.",
        "- `plan.json`, `*_manifest.csv`, `image_audit.json`, `source/`: settings, image lists, audit and code snapshot.",
        "- `label_audit.json`, `negative_metadata_status.json`, `*_new_downloads.jsonl`: labels and download provenance.",
        "- `runs/cnn_100000_images_seed42_20261013/` and `runs/vit_100000_images_seed42_20261013/` "
        "at the project root: `best.pt`, `last.pt`, history, settings and each test prediction.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    verification = dict(status="passed", completed_runs_including_prior_sizes=8, new_completed_runs=2,
        new_training_epochs=20, identical_images_within_each_size=True,
        original_validation_and_test_preserved=True, source_unchanged_during_training=True,
        test_metrics_recomputed=True, independent_pairwise_auc_verified=True,
        checkpoints_selected_only_by_validation=True, one_million_unique_images_run=False)
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    status = json.loads((OUT / "status.json").read_text())
    status.update(status="complete", verified_at=datetime.now().astimezone().isoformat(), report=str(OUT / "REPORT.md"))
    (OUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(verification, indent=2))
    for r in results[-2:]:
        print(r["model"], json.dumps(r["test"]))


if __name__ == "__main__":
    main()
