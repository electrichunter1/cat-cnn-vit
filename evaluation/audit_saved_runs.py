"""Recheck the frozen all-image experiment without changing its historical files.

Run from the repository root: python -m evaluation.audit_saved_runs
Historical absolute paths are resolved by split, class, and image filename.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from data.cat_data import build_transform
from evaluation.compare import read_verified_run
from training.train import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
RUNS = {m: ROOT / f"runs/{m}_all_100808_images_seed42_20261014" for m in ("cnn", "vit")}


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def image_key(path):
    return Path(path.replace("\\", "/")).stem


def resolve_image(path):
    parts = Path(path.replace("\\", "/")).parts
    index = parts.index("downloaded_images")
    return ROOT.joinpath("data/assets", *parts[index:])


def independent_metrics(targets, predicted, scores):
    """Use direct counting/pairwise AUC, independent of project's metric code."""
    tn = int(np.sum((targets == 0) & (predicted == 0)))
    fp = int(np.sum((targets == 0) & (predicted == 1)))
    fn = int(np.sum((targets == 1) & (predicted == 0)))
    tp = int(np.sum((targets == 1) & (predicted == 1)))
    cat_recall = tp / (tp + fn)
    noncat_recall = tn / (tn + fp)
    cat_f1 = 2 * tp / (2 * tp + fp + fn)
    noncat_f1 = 2 * tn / (2 * tn + fp + fn)
    cat_scores = scores[targets == 1, None]
    noncat_scores = scores[targets == 0][None, :]
    auc = float(((cat_scores > noncat_scores) + 0.5 * (cat_scores == noncat_scores)).mean())
    return {"confusion_matrix": [[tn, fp], [fn, tp]], "accuracy": (tn + tp) / len(targets),
            "balanced_accuracy": (cat_recall + noncat_recall) / 2,
            "cat_recall": cat_recall, "not_cat_recall": noncat_recall,
            "cat_f1": cat_f1, "not_cat_f1": noncat_f1,
            "macro_f1": (cat_f1 + noncat_f1) / 2, "roc_auc": auc}


def paired_bootstrap(targets, predictions, repeats=10000, seed=20261028):
    """Resample the same images for both models, separately within true classes."""
    rng = np.random.default_rng(seed)
    neg = np.flatnonzero(targets == 0)
    pos = np.flatnonzero(targets == 1)
    collected = defaultdict(list)
    for start in range(0, repeats, 500):
        count = min(500, repeats - start)
        i0 = rng.choice(neg, (count, len(neg)), replace=True)
        i1 = rng.choice(pos, (count, len(pos)), replace=True)
        bootstrap = {}
        for name, pred in predictions.items():
            r0 = (pred[i0] == 0).mean(1)
            r1 = (pred[i1] == 1).mean(1)
            bootstrap[name] = {"balanced_accuracy": (r0 + r1) / 2,
                               "accuracy": (r0 * len(neg) + r1 * len(pos)) / len(targets)}
            for metric, values in bootstrap[name].items():
                collected[f"{name}_{metric}"].append(values)
        for metric in ("balanced_accuracy", "accuracy"):
            collected[f"cnn_minus_vit_{metric}"].append(bootstrap["cnn"][metric] - bootstrap["vit"][metric])
    return {"method": "Paired percentile bootstrap, resampled separately within each true class",
            "repeats": repeats, "seed": seed,
            "scope": "Fixed checkpoints and this image collection; preserves test class counts. Does not cover training-seed variation, label errors, source bias, or repeated test-set use.",
            "intervals_95": {name: np.quantile(np.concatenate(value), [0.025, 0.975]).tolist()
                             for name, value in collected.items()}}


class FrozenPhotos(Dataset):
    def __init__(self, records, image_size):
        self.records = records
        self.transform = build_transform(image_size, training=False)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(resolve_image(row["path"])) as image:
            return self.transform(image.convert("RGB")), int(row["target"])


def fresh_inference(name, records, device):
    model, checkpoint = load_checkpoint(RUNS[name] / "best.pt", device)
    loader = DataLoader(FrozenPhotos(records, checkpoint["model_config"]["image_size"]),
                        batch_size=64, shuffle=False, num_workers=0)
    scores, predictions, targets = [], [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            scores.extend(logits.softmax(1)[:, 1].cpu().tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.tolist())
    expected = np.array([float(row["cat_score"]) for row in records])
    expected_pred = np.array([int(row["prediction"]) for row in records])
    scores = np.array(scores)
    predicted = np.array(predictions)
    return {"device": str(device), "seconds": time.perf_counter() - start,
            "checkpoint_epoch": checkpoint["epoch"], "images": len(records),
            "max_absolute_cat_score_difference": float(np.max(np.abs(scores - expected))),
            "mean_absolute_cat_score_difference": float(np.mean(np.abs(scores - expected))),
            "prediction_disagreements": int(np.sum(predicted != expected_pred)),
            "metrics": independent_metrics(np.array(targets), predicted, scores),
            "checkpoint_sha256": hashlib.sha256((RUNS[name] / "best.pt").read_bytes()).hexdigest()}


def make_report(result):
    m = result["models"]
    lines = ["# Independent evaluation audit — October 28, 2026", "",
             "The existing saved models reproduce their recorded test predictions. Both are learning a signal, but their balanced performance is modest. A 100,808-image training set does not by itself guarantee strong generalization.", "",
             "## Verified results", "",
             "| Model | Accuracy | Balanced accuracy | Cat recall | Non-cat recall | Macro F1 | AUC |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, info in m.items():
        v = info["recomputed_saved_metrics"]
        lines.append(f"| {name.upper()} | {v['accuracy']:.2%} | {v['balanced_accuracy']:.2%} | {v['cat_recall']:.2%} | {v['not_cat_recall']:.2%} | {v['macro_f1']:.4f} | {v['roc_auc']:.4f} |")
    v = result["always_cat"]
    lines += [f"| Always cat | {v['accuracy']:.2%} | 50.00% | 100.00% | 0.00% | {v['macro_f1']:.4f} | 0.5000 |", "",
              "Rows of every confusion matrix are true [non-cat, cat]; columns are predicted [non-cat, cat].", "",
              "| Model | TN | FP | FN | TP | Selected epoch | Fresh prediction changes |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, info in m.items():
        (tn, fp), (fn, tp) = info["recomputed_saved_metrics"]["confusion_matrix"]
        lines.append(f"| {name.upper()} | {tn} | {fp} | {fn} | {tp} | {info['selected_epoch']} | {info['fresh_inference']['prediction_disagreements']} |")
    score_differences = "; ".join(f"{name.upper()} on {info['fresh_inference']['device']}: {info['fresh_inference']['max_absolute_cat_score_difference']:.3g}"
                                  for name, info in m.items())
    lines += ["", f"Maximum absolute differences between fresh and saved cat probabilities: {score_differences}. The selected checkpoint SHA-256 values and device are recorded in the JSON."]
    intervals = result["paired_bootstrap"]["intervals_95"]
    difference = m["cnn"]["recomputed_saved_metrics"]["balanced_accuracy"] - m["vit"]["recomputed_saved_metrics"]["balanced_accuracy"]
    lo, hi = intervals["cnn_minus_vit_balanced_accuracy"]
    lines += ["", f"CNN minus ViT balanced accuracy is **{100*difference:.2f} percentage points**; the paired stratified bootstrap 95% interval is **{100*lo:.2f} to {100*hi:.2f} points**. This interval describes image-sampling uncertainty for these two fixed checkpoints, not variation across training seeds or all possible future images.", "",
              "## Data and metric integrity", "",
              "- Train: 49,808 cats + 51,000 non-cats = 100,808 downloaded photographs. Validation: 350 cats + 66 non-cats = 416. Test: 1,038 cats + 194 non-cats = 1,232.",
              "- Test prevalence is 84.25% cats. Always predicting cat wins on ordinary accuracy, while its balanced accuracy is exactly chance. Model accuracy and cat F1 alone overstate practical usefulness here.",
              "- Both model manifests are byte-identical per split and match saved SHA-256 hashes. Predictions match their test manifests in order, IDs, and targets. Image IDs do not overlap between train, validation, and test.",
              "- Current JPG counts and the presence of all frozen-manifest files were checked. Every held-out test image was freshly decoded for inference, and its bytes were rehashed against the October 14 audit. The 100,808 training images were not all freshly decoded or rehashed during this audit.",
              "- The saved October 14 audit contains 102,456 image SHA-256 entries and no repeated byte hash, including across splits. That rules out exact duplicates in that recorded audit, not visually similar or recompressed copies.",
              "- There are 482,782 explicitly labeled training IDs in the source lists; 100,808 were downloaded. The downloaded collection is a subset, with possible availability/source bias.",
              "- Checkpoint selection is validation balanced accuracy, using the earliest epoch on ties. Test results do not select an epoch in the implemented training loop.", "",
              "## What the learning curves show", ""]
    for name, info in m.items():
        c = info["learning_curve_summary"]
        lines += [f"**{name.upper()}** has {info['parameters']:,} parameters. Training balanced accuracy rises from {c['train_balanced_accuracy_first']:.2%} to {c['train_balanced_accuracy_last']:.2%}; training loss changes from {c['train_loss_first']:.4f} to {c['train_loss_last']:.4f}. Best validation balanced accuracy is {c['validation_best_balanced_accuracy']:.2%} at epoch {info['selected_epoch']}; epoch 10 validation is {c['validation_balanced_accuracy_last']:.2%}. Validation loss changes from {c['validation_loss_first']:.4f} to {c['validation_loss_last']:.4f}.", ""]
    lines += ["Training metrics are measured while weights change and training augmentation/dropout are active; validation runs use evaluation mode on different images. Their numerical gap is not a pure overfitting estimate. Nevertheless, continued training improvement without matching validation improvement shows that simply extending this same recipe is not demonstrated to solve the generalization problem.", "",
              "## Why 100,000 images can still give these results", "",
              "1. **Small scratch-trained models and a limited recipe.** The CNN has 93,730 parameters and local receptive fields plus global average pooling; the ViT has 900,482 parameters. Both start from random weights and receive only 10 epochs at 128×128, one seed and one shared AdamW recipe. The recipe is controlled, but not separately tuned for each architecture. A large photo count does not make these models equivalent to pretrained modern classifiers.",
              "2. **Class and distribution differences.** Training is almost balanced, but validation and test are roughly 84% cats, with only 66 validation negatives and 194 test negatives. Model/epoch selection on 66 negatives is noisy: changing one negative prediction changes validation balanced accuracy by about 0.76 percentage points. Differences in downloaded sources or visual composition are plausible contributors, not established causes here.",
              "3. **The whole scene is the task input.** Inputs are full images resized to a 128×128 square, with possible aspect-ratio distortion. There are no cat bounding-box crops. Small or obscured cats lose detail; backgrounds can correlate with labels. Heatmaps and controlled occlusion are needed to test specific examples of background reliance rather than assuming it.",
              "4. **The evaluation has limits.** These checkpoints share one test set with several earlier training-size experiments. Each run uses validation selection, but after repeated comparisons the test set is no longer an untouched final benchmark for future decisions. The model difference from one seed does not establish a general CNN-over-ViT result.", "",
              "## Ranked next experiments", "",
              "1. Inspect failure cases and heatmaps; manually verify the labels of a balanced selection of false positives/negatives, and stratify by object size, full-scene composition, and image source. Do not fix labels based on model predictions alone.",
              "2. Use validation-only threshold/recipe selection and preserve a fresh final holdout. Enlarge validation negatives and assess balanced metrics with uncertainty. Repeatedly inspecting this test set is useful diagnosis, but not a clean final confirmation.",
              "3. Add a pretrained vision baseline on the exact same frozen image lists; compare frozen features with fine-tuning. This tests whether representation/optimization is limiting performance before downloading many more photos.",
              "4. Test better spatial preprocessing (aspect-ratio-preserving resize/crop or padding, then higher resolution) under the same split. Measure performance for small-cat cases specifically.",
              "5. Tune each scratch architecture separately using validation only, including learning-rate schedule, regularization, augmentation and training budget; repeat at least three seeds and report the distribution. Keep the current one-recipe comparison as a historical baseline.", "",
              "## Reproduction", "",
              "`python -m evaluation.audit_saved_runs --device auto`", "",
              "The machine-readable JSON records hashes, fresh inference differences, exact counts, per-epoch metrics, bootstrap settings, and verification boundaries. Historical `runs/` files are left unchanged.", ""]
    return "\n".join(lines)


def make_plot(result, output):
    """Optional presentation chart; numerical audit does not require Matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ImportError:
        return False
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = {"cnn": "#216478", "vit": "#B45B37"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    fig.suptitle("100,808 training images: what the saved models learned", fontsize=21, weight="bold")
    ax = axes[0, 0]
    names = ["cnn", "vit"]
    values = [result["models"][m]["recomputed_saved_metrics"]["balanced_accuracy"] for m in names]
    bounds = np.array([result["paired_bootstrap"]["intervals_95"][f"{m}_balanced_accuracy"] for m in names])
    ax.bar([0, 1], values, color=[colors[m] for m in names], width=0.58)
    ax.errorbar([0, 1], values, yerr=[np.array(values) - bounds[:, 0], bounds[:, 1] - np.array(values)],
                fmt="none", color="#172C33", capsize=5)
    ax.axhline(0.5, color="#666666", linestyle="--", label="Always-cat baseline / chance balanced accuracy")
    for i, v in enumerate(values):
        ax.text(i, bounds[i, 1] + 0.018, f"{v:.2%}", ha="center", weight="bold", fontsize=13)
    ax.set(xticks=[0, 1], xticklabels=["CNN", "ViT"], ylim=(0, 1), title="Test balanced accuracy with 95% image-bootstrap intervals")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.text(0.5, -0.17, "1,232 test images; intervals condition on these fixed checkpoints", ha="center", transform=ax.transAxes, fontsize=9)
    ax = axes[0, 1]
    x = np.array([0, 1])
    width = 0.34
    for i, name in enumerate(names):
        metric = result["models"][name]["recomputed_saved_metrics"]
        v = [metric["cat_recall"], metric["not_cat_recall"]]
        bars = ax.bar(x + (i - 0.5) * width, v, width=width, color=colors[name], label=name.upper())
        ax.bar_label(bars, labels=[f"{a:.1%}" for a in v], padding=4, fontsize=11)
    ax.set(xticks=x, xticklabels=["Cat recall\n1,038 true cats", "Non-cat recall\n194 true non-cats"],
           ylim=(0, 1), title="Both models miss many non-cats")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    for name, ax in zip(names, axes[1]):
        info = result["models"][name]
        history = info["history"]
        epochs = [h["epoch"] for h in history]
        ax.plot(epochs, [h["train"]["balanced_accuracy"] for h in history], "o-", color=colors[name], label="Training")
        ax.plot(epochs, [h["validation"]["balanced_accuracy"] for h in history], "s--", color="#364750", label="Validation")
        ax.axvline(info["selected_epoch"], color="#888888", alpha=0.65, linestyle=":", label=f"Selected epoch {info['selected_epoch']}")
        ax.axhline(0.5, color="#AAAAAA", linewidth=0.8)
        ax.set(title=f"{name.upper()}: training improves faster than validation", xlabel="Epoch", ylabel="Balanced accuracy",
               xticks=epochs, ylim=(0.47, 0.77))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    exact_scores = all(info["fresh_inference"]["max_absolute_cat_score_difference"] == 0 for info in result["models"].values())
    fresh_note = "every stored test probability exactly" if exact_scores else "all stored test labels; score differences are logged"
    fig.supxlabel(f"Fresh evaluation reproduced {fresh_note}. Training curves use augmented inputs while weights change.", fontsize=10)
    fig.savefig(output / "summary_metrics.png", dpi=150, facecolor="white")
    fig.savefig(output / "summary_metrics.pdf", facecolor="white")
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/interpretability_20261028")
    args = parser.parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    verified = {name: read_verified_run(run) for name, run in RUNS.items()}
    records = {name: rows(run / "test/predictions.csv") for name, run in RUNS.items()}
    assert [(r["path"], r["target"]) for r in records["cnn"]] == [(r["path"], r["target"]) for r in records["vit"]]
    assert verified["cnn"]["manifest_sha256"] == verified["vit"]["manifest_sha256"]
    split_records = {split: rows(RUNS["cnn"] / filename) for split, filename in
                     (("train", "train_manifest.csv"), ("validation", "validation_manifest.csv"), ("test", "test/manifest.csv"))}
    split_ids = {split: {image_key(r["path"]) for r in entries} for split, entries in split_records.items()}
    for split, entries in split_records.items():
        assert len(split_ids[split]) == len(entries)
        assert all(resolve_image(row["path"]).is_file() for row in entries)
    overlap = {f"{a}_{b}": len(split_ids[a] & split_ids[b]) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    assert not any(overlap.values())
    local_counts = {split: {label: len(list((ROOT / "data/assets/downloaded_images" / split / label).glob("*.jpg")))
                            for label in ("cat", "not_cat")} for split in split_ids}
    previous_audit = json.loads((ROOT / "reports/cnn_vs_vit_all_images_20261014/image_audit.json").read_text())
    digest_groups = defaultdict(list)
    prior_by_id = {}
    for item in previous_audit["files"]:
        digest_groups[item["sha256"]].append((item["split"], image_key(item["path"])))
        prior_by_id[image_key(item["path"])] = item["sha256"]
    assert len(prior_by_id) == 102456
    fresh_test_hash_mismatch = [image_key(row["path"]) for row in records["cnn"]
                                if hashlib.sha256(resolve_image(row["path"]).read_bytes()).hexdigest() != prior_by_id[image_key(row["path"])]]
    assert not fresh_test_hash_mismatch
    targets = np.array([int(row["target"]) for row in records["cnn"]])
    predictions = {name: np.array([int(row["prediction"]) for row in entries]) for name, entries in records.items()}
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "models": {},
              "same_model_manifests_sha256": verified["cnn"]["manifest_sha256"], "same_prediction_order_targets": True,
              "cross_split_image_id_overlap": overlap, "current_downloaded_jpg_counts": local_counts,
              "all_frozen_manifest_images_present": True,
              "prior_image_audit": {"scope": "Saved October 14 byte hashes, not a fresh training-image decode/hash audit",
                                    "recorded_files": len(previous_audit["files"]),
                                    "duplicate_byte_hash_groups": sum(len(v) > 1 for v in digest_groups.values()),
                                    "cross_split_duplicate_byte_hash_groups": sum(len({a for a, b in v}) > 1 for v in digest_groups.values()),
                                    "fresh_test_images_rehashed": len(records["cnn"]), "fresh_test_hash_mismatches": fresh_test_hash_mismatch},
              "always_cat": independent_metrics(targets, np.ones(len(targets), dtype=int), np.ones(len(targets))),
              "paired_bootstrap": paired_bootstrap(targets, predictions)}
    for name in RUNS:
        scores = np.array([float(row["cat_score"]) for row in records[name]])
        calculated = independent_metrics(targets, predictions[name], scores)
        assert all(np.allclose(calculated[key], verified[name]["test"][key], rtol=0, atol=1e-12) for key in calculated)
        history = [json.loads(line) for line in (RUNS[name] / "history.jsonl").read_text().splitlines()]
        best = max(history, key=lambda row: row["validation"]["balanced_accuracy"])
        first, last = history[0], history[-1]
        result["models"][name] = {"recomputed_saved_metrics": calculated,
                                  "parameters": verified[name]["config"]["parameters"], "selected_epoch": best["epoch"],
                                  "learning_curve_summary": {
                                      "train_balanced_accuracy_first": first["train"]["balanced_accuracy"],
                                      "train_balanced_accuracy_last": last["train"]["balanced_accuracy"],
                                      "train_loss_first": first["train"]["loss"], "train_loss_last": last["train"]["loss"],
                                      "validation_best_balanced_accuracy": best["validation"]["balanced_accuracy"],
                                      "validation_balanced_accuracy_last": last["validation"]["balanced_accuracy"],
                                      "validation_loss_first": first["validation"]["loss"], "validation_loss_last": last["validation"]["loss"]},
                                  "history": [{"epoch": x["epoch"], "train": x["train"], "validation": x["validation"]} for x in history],
                                  "fresh_inference": fresh_inference(name, records[name], device)}
        assert result["models"][name]["fresh_inference"]["prediction_disagreements"] == 0
        assert result["models"][name]["fresh_inference"]["max_absolute_cat_score_difference"] < 1e-4
        print(name, json.dumps(result["models"][name]["fresh_inference"]), flush=True)
    (args.output / "evaluation_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "evaluation_audit.md").write_text(make_report(result))
    make_plot(result, args.output)
    print(json.dumps({"output": str(args.output), "paired_bootstrap": result["paired_bootstrap"], "counts": local_counts}, indent=2))


if __name__ == "__main__":
    main()
