"""Verify the finished full-collection runs and compare them with earlier runs.

Read saved predictions instead of running the models again. Training chooses its
checkpoint on validation; this report never changes a model or its settings.
"""

import csv
from datetime import datetime
from zoneinfo import ZoneInfo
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


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    total = plan["unique_training_images"]
    assert total == plan["datasets"]["train"]["total"]
    hashes = json.loads((OUT / "source_hashes.json").read_text())
    for path, digest in hashes.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Source changed during the experiment: {path}")

    # Verify that this collection actually includes the complete earlier 100k
    # subset, and record which additional images and labels were introduced.
    def manifest_entries(path):
        with path.open() as handle:
            return {(r["path"], int(r["target"])) for r in csv.DictReader(handle)}

    current_images = manifest_entries(OUT / "train_manifest.csv")
    prior_images = manifest_entries(ROOT / "runs/cnn_100000_images_seed42_20261013/train_manifest.csv")
    assert prior_images <= current_images
    added_images = current_images - prior_images
    additions = {"cat": sum(t == 1 for _, t in added_images),
                 "not_cat": sum(t == 0 for _, t in added_images)}
    save("added_images.json", {"count": len(added_images), "by_class": additions,
                              "previous_100000_is_subset": True,
                              "images": [{"path": p, "target": t} for p, t in sorted(added_images)]})

    results = []
    histories = {}
    for size in (100, 1000, 10000, 100000, total):
        for model in ("cnn", "vit"):
            if size == total:
                folder = ROOT / "runs" / f"{model}_all_{total}_images_seed42_20261014"
            else:
                date = "20261007" if size == 100 else "20261013"
                folder = ROOT / "runs" / f"{model}_{size}_images_seed42_{date}"
            verified = read_verified_run(folder)
            config, metrics = verified["config"], verified["test"]
            assert config["train"]["total"] == size
            for key, value in {"epochs": 10, "batch_size": 20, "seed": 42,
                               "image_size": 128, "lr": .0003, "weight_decay": .0001}.items():
                assert config[key] == value, (folder, key)
            assert metrics["images"] == 1232
            for split in ("validation", "test"):
                assert verified["manifest_sha256"][split] == plan["manifest_sha256"][split]
            if size == total:
                assert verified["manifest_sha256"]["train"] == plan["manifest_sha256"]["train"]
                assert verified["optimizer_updates"] == plan["optimizer_updates_per_model"]
                assert verified["training_image_presentations"] == plan["image_uses_per_model"]
            history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
            assert all(sum(map(sum, h["train"]["confusion_matrix"])) == size for h in history)
            assert all(sum(map(sum, h["validation"]["confusion_matrix"])) == 416 for h in history)
            histories[(size, model)] = history

            # An independently expressed AUC calculation checks all cat/non-cat
            # score pairs. Tied scores receive half credit.
            with (folder / "test/predictions.csv").open() as handle:
                predictions = list(csv.DictReader(handle))
            cats = np.array([float(r["cat_score"]) for r in predictions if int(r["target"]) == 1])
            negatives = np.array([float(r["cat_score"]) for r in predictions if int(r["target"]) == 0])
            pairs = cats[:, None] - negatives[None, :]
            auc = float(((pairs > 0) + .5 * (pairs == 0)).mean())
            assert abs(auc - metrics["roc_auc"]) < 1e-12
            assert all(int(r["prediction"]) == int(float(r["cat_score"]) > .5) for r in predictions)
            verified["independent_pairwise_auc"] = auc
            results.append(verified)
    for size in (100, 1000, 10000, 100000, total):
        pair = [r for r in results if r["config"]["train"]["total"] == size]
        assert pair[0]["manifest_sha256"] == pair[1]["manifest_sha256"]
    save("scaling_results.json", {"plan": plan, "runs": results})

    fields = ["model", "training_images", "cats", "non_cats", "epochs", "updates", "selected_epoch",
              "accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc", "cat_recall",
              "not_cat_recall", "train_seconds", "validation_seconds", "test_seconds"]
    with (OUT / "scaling_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            c, m = result["config"], result["test"]
            writer.writerow(dict(model=result["model"], training_images=c["train"]["total"],
                cats=c["train"]["class_counts"]["cat"], non_cats=c["train"]["class_counts"]["not_cat"],
                epochs=c["epochs"], updates=result["optimizer_updates"], selected_epoch=m["checkpoint_epoch"],
                **{k: m[k] for k in ("accuracy", "balanced_accuracy", "cat_f1", "macro_f1", "roc_auc", "cat_recall", "not_cat_recall")},
                train_seconds=result["train_seconds"], validation_seconds=result["validation_seconds"],
                test_seconds=m["evaluation_seconds"]))

    def result_for(size, model):
        return next(r for r in results if r["model"] == model and r["config"]["train"]["total"] == size)

    # Two adjacent sizes would overlap on a log-size chart. Compare them as
    # explicitly labelled groups, with zero-based axes and exact values.
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = {"cnn": "#087F83", "vit": "#7451A8"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), layout="constrained")
    for ax, key, title in zip(axes, ("balanced_accuracy", "macro_f1", "roc_auc"),
                             ("Balanced accuracy", "Macro F1", "ROC AUC")):
        for i, model in enumerate(("cnn", "vit")):
            xs = np.arange(2) + (-.18 if i == 0 else .18)
            ys = [result_for(n, model)["test"][key] for n in (100000, total)]
            bars = ax.bar(xs, ys, width=.34, color=colors[model], label="CNN" if model == "cnn" else "ViT")
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in ys], padding=4, fontsize=10)
        ax.axhline(.4572687224669604 if key == "macro_f1" else .5,
                   color="#838b94", linestyle="--", linewidth=1.2, label="Always-cat baseline")
        ax.set(xticks=[0, 1], xticklabels=["Previous 100,000", f"All {total:,}"],
               ylim=(0, 1.03), title=title, ylabel="Test score")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=9, loc="upper left")
    fig.suptitle(f"CNN vs ViT: adding the remaining {total - 100000:,} downloaded training images", fontsize=15, weight="bold")
    fig.supxlabel("Same 1,232 test images · fresh weights · 10 epochs · one seed per setting", fontsize=10)
    fig.savefig(OUT / "previous_vs_all.png", dpi=180)
    fig.savefig(OUT / "previous_vs_all.svg")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for col, model in enumerate(("cnn", "vit")):
        history = histories[(total, model)]
        chosen = result_for(total, model)["test"]["checkpoint_epoch"]
        for row, metric in enumerate(("balanced_accuracy", "loss")):
            ax = axes[row, col]
            xs = [h["epoch"] for h in history]
            ax.plot(xs, [h["train"][metric] for h in history], "o-", color=colors[model], label="Training")
            ax.plot(xs, [h["validation"][metric] for h in history], "s--", color="#b56b24", label="Validation")
            ax.axvline(chosen, color="#7c8790", linestyle=":", label="Selected epoch")
            ax.set(title=f"{model.upper()} · all {total:,} images", xlabel="Epoch", xticks=xs,
                   ylabel="Balanced accuracy" if metric == "balanced_accuracy" else "Cross-entropy loss")
            if metric == "balanced_accuracy":
                ax.set_ylim(0, 1.02)
            ax.grid(alpha=.18)
            ax.legend(fontsize=9)
    fig.suptitle("Training progress and checkpoint selection", fontsize=16, weight="bold")
    fig.supxlabel("Training uses augmentation, changing weights and class-weighted loss; validation does not.", fontsize=10)
    fig.savefig(OUT / "learning_curves.png", dpi=180)
    fig.savefig(OUT / "learning_curves.svg")
    plt.close(fig)

    counts = plan["datasets"]["train"]["class_counts"]
    lines = ["# CNN vs ViT: all available downloaded training images", "",
        f"Both models completed **10 epochs on all {total:,} usable downloaded training images**: "
        f"**{counts['cat']:,} cats** and **{counts['not_cat']:,} non-cats**. "
        "They started from fresh random weights and used the same frozen image list.", "",
        f"This adds **{total - 100000:,} images ({(total - 100000) / 100000:.3%})** to the previous 100,000-image run: "
        f"{additions['cat']:,} additional cats and {additions['not_cat']:,} additional non-cats. "
        "All available means the images downloaded into this project, not every image ID in Open Images. "
        "The source lists 482,782 explicitly labeled training IDs; many are not downloaded and some are unavailable.", "",
        "## Data and training", "",
        "| Split | Cats | Non-cats | Images |", "| --- | ---: | ---: | ---: |"]
    for split in ("train", "validation", "test"):
        d = plan["datasets"][split]
        lines.append(f"| {split.capitalize()} | {d['class_counts']['cat']:,} | {d['class_counts']['not_cat']:,} | {d['total']:,} |")
    lines += ["", f"Each epoch has **{plan['batches_per_epoch']:,} batches**: "
        f"{total // 20:,} full batches of 20 images and one final batch of {plan['last_batch_images']} images. "
        f"Ten epochs give **{plan['optimizer_updates_per_model']:,} weight updates** and "
        f"**{plan['image_uses_per_model']:,} image uses per model**. Repeated uses do not increase the unique image count.", "",
        "The recipe is unchanged: 128×128 inputs, CNN with 93,730 parameters, ViT with 900,482 parameters, "
        "AdamW learning rate 0.0003, weight decay 0.0001, seed 42, two loader workers, and Apple MPS. "
        "Training uses horizontal flips and mild color changes. Inverse-frequency loss weights account for the class counts. "
        "No pretrained weights or gradient boosting were used.", "",
        "After each epoch, validation checks 416 separate images without updating weights. The checkpoint with the "
        "highest validation balanced accuracy is selected; the earliest wins a tie. Only that checkpoint is scored "
        "on the same 1,232 test images as before. The test set does not select an epoch or change this run's settings.", "",
        "## New test results", "",
        "| Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC | Selected epoch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model in ("cnn", "vit"):
        m = result_for(total, model)["test"]
        lines.append(f"| {model.upper()} | {m['accuracy']:.2%} | {m['balanced_accuracy']:.2%} | {m['cat_f1']:.4f} | {m['macro_f1']:.4f} | {m['roc_auc']:.4f} | {m['checkpoint_epoch']} |")
    lines += ["| Always cat | 84.25% | 50.00% | 0.9145 | 0.4573 | 0.5000 | — |", "",
        "The test set is mostly cats, so the always-cat baseline is essential. Balanced accuracy weights each class's "
        "recall equally; macro F1 averages both classes' F1 scores. ROC AUC measures cat/non-cat score ranking "
        "(0.5 is chance). Classification predicts cat when P(cat) > 0.50; ties choose non-cat.", "",
        "## Change from the previous 100,000-image experiment", "",
        "| Model | Accuracy change | Balanced-accuracy change | Macro-F1 change | AUC change |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for model in ("cnn", "vit"):
        a, b = [result_for(n, model)["test"] for n in (100000, total)]
        lines.append(f"| {model.upper()} | {(b['accuracy']-a['accuracy'])*100:+.2f} pp | "
                     f"{(b['balanced_accuracy']-a['balanced_accuracy'])*100:+.2f} pp | "
                     f"{b['macro_f1']-a['macro_f1']:+.4f} | {b['roc_auc']-a['roc_auc']:+.4f} |")
    previous_cnn, current_cnn = [result_for(n, "cnn")["test"] for n in (100000, total)]
    lines += ["", f"The CNN's non-cat recall changed from {previous_cnn['not_cat_recall']:.2%} to "
        f"{current_cnn['not_cat_recall']:.2%}, while its cat recall changed from "
        f"{previous_cnn['cat_recall']:.2%} to {current_cnn['cat_recall']:.2%}. "
        "It identified more non-cats, at the cost of missing more cats. Because cats dominate this test set, "
        "ordinary accuracy fell even though balanced accuracy improved."]
    lines += ["", "pp means percentage points. These are descriptive differences from one run per setting. "
        "The extra images also change batch composition, class weights, and the number of updates. "
        "They do not establish a statistically significant improvement or a general architecture ranking.", "",
        "![Previous 100,000 versus all available training images](previous_vs_all.png)", "",
        "## All completed training sizes", "",
        "| Images | Model | Accuracy | Balanced accuracy | Cat F1 | Macro F1 | ROC AUC |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for result in results:
        m = result["test"]
        lines.append(f"| {result['config']['train']['total']:,} | {result['model'].upper()} | {m['accuracy']:.2%} | "
                     f"{m['balanced_accuracy']:.2%} | {m['cat_f1']:.4f} | {m['macro_f1']:.4f} | {m['roc_auc']:.4f} |")
    lines += ["", "The earlier 100/1,000/10,000 runs sampled from a smaller available negative-image pool. "
        "Within every size, both architectures share identical images; across all sizes, the comparisons are not "
        "a pure isolation of dataset quantity or compute. Models have unequal parameter counts and only one seed. "
        "Repeated inspection of this fixed test set also limits its role as an untouched final benchmark.", "",
        "## Runtime and mistakes", "",
        "| Model | Train + validation | Test | True negative | False positive | False negative | True positive |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model in ("cnn", "vit"):
        r = result_for(total, model)
        (tn, fp), (fn, tp) = r["test"]["confusion_matrix"]
        lines.append(f"| {model.upper()} | {r['train_and_validation_seconds']/60:.2f} min | {r['test']['evaluation_seconds']:.2f} s | {tn} | {fp} | {fn} | {tp} |")
    lines += ["", "Times include loading and metric calculation; training totals exclude setup and checkpoint writes. "
        "Test timings exclude model loading. macOS sleep interrupted ViT training during this experiment; "
        "the process timers and actual wall-clock completion time can differ. See `runtime_note.json`.", "",
        "![New training and validation curves](learning_curves.png)", "",
        "## Files and verification", "",
        "Every available labeled image was decoded and hashed before training. Exact duplicate training files "
        "and copies of held-out images are excluded by the runner; near-duplicate detection is not comprehensive. "
        f"This run excluded {plan['exclusions']} training paths. Image IDs are disjoint across splits. "
        "Manifest hashes match between models, and the original validation and test lists are unchanged. "
        "Metrics were recomputed from all saved test predictions, including an independent pairwise AUC check.", "",
        "- `plan.json`, `*_manifest.csv`, `image_audit.json`: recipe, exact images, decode/hash audit.",
        "- `scaling_results.csv` / `.json`: results from all ten completed runs.",
        "- `comparison_all/`: new-model metrics and confusion matrices.",
        "- `source/`, `source_hashes.json`, `verification.json`: code snapshot and checks.", ""]
    for model in ("cnn", "vit"):
        run = Path(result_for(total, model)["run"])
        lines += [f"{model.upper()} selected checkpoint: `{run.relative_to(ROOT)}/best.pt`", "",
            "```bash", f".venv/bin/python -m inference.predict {run.relative_to(ROOT)}/best.pt /path/to/photo.jpg", "```", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    comparison_path = OUT / "comparison_all/comparison.md"
    comparison_text = comparison_path.read_text().replace(
        "The downloaded training collection remains incomplete; this pilot samples only available files.",
        "This run uses every usable downloaded training image. The full source collection is not completely downloaded.")
    timing_note = "macOS sleep interrupted ViT training; these process timers do not equal uninterrupted wall-clock runtime."
    if timing_note not in comparison_text:
        comparison_text = comparison_text.replace("**TEST RESULTS**", timing_note + "\n\n**TEST RESULTS**")
    comparison_path.write_text(comparison_text)
    verification = dict(status="passed", new_completed_runs=2, completed_runs_including_prior_sizes=10,
        new_training_epochs=20, unique_training_images=total, all_usable_downloaded_training_images=True,
        old_100000_images_included=True, added_images=len(added_images), added_by_class=additions,
        identical_images_within_each_size=True, original_validation_and_test_preserved=True,
        source_unchanged_during_training=True, test_metrics_recomputed=True,
        independent_pairwise_auc_verified=True, checkpoint_selection_uses_validation_only=True)
    save("verification.json", verification)
    status = json.loads((OUT / "status.json").read_text())
    status.update(status="complete", verified_at=datetime.now(ZoneInfo("America/New_York")).isoformat(),
                  report=str(OUT / "REPORT.md"))
    save("status.json", status)
    print(json.dumps(verification, indent=2))
    for model in ("cnn", "vit"):
        print(model, json.dumps(result_for(total, model)["test"]))


if __name__ == "__main__":
    main()
