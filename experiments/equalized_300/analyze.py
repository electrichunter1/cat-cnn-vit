"""Recompute all 54 runs and prepare the paper's tables and figures on the CPU.

Run on the host holding the complete fresh, imported Mac, and historical runs.
The exported JSON, CSV, NPZ, PNG, and PDF files are portable to either machine.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from .data import read, save, sha, verify_cache
from .inventory import LOOKS, MILESTONES, SEEDS, SIZES, grid
from .mac_finish import numpy_metrics
from .models import ARCHITECTURES
from .windows_audit_fresh import epoch_hashes
from .worker import REUSED, ROOT, source_hashes


LABELS = {"cnn32": "CNN-32", "cnn64": "CNN-64", "cnn128": "CNN-128",
          "resnet18_half": "Half-width ResNet-18", "vit128": "ViT-128",
          "vit256": "ViT-256", "convstem_vit128": "Conv-stem ViT-128",
          "efficientnet_b0": "EfficientNet-B0", "deit_tiny": "DeiT-Tiny"}
METRICS = ("balanced_accuracy", "accuracy", "cat_precision", "cat_recall",
           "not_cat_recall", "cat_f1", "macro_f1", "roc_auc", "cross_entropy")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_metrics(record):
    """Resolve the historical metric names and derive its missing F1 values."""
    result = dict(record)
    for old, new in (("recall", "cat_recall"), ("specificity", "not_cat_recall"),
                     ("precision", "cat_precision")):
        if new not in result and old in result:
            result[new] = result[old]
    if "cat_f1" not in result:
        tp, fp, tn, fn = (result[k] for k in ("tp", "fp", "tn", "fn"))
        result["cat_f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
        negative_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
        result["macro_f1"] = (result["cat_f1"] + negative_f1) / 2
    return {key: float(result[key]) for key in METRICS}


def bootstrap_primary(values, targets, labels, repeats=2000, seed=20261116):
    """Reuse the prior seven-stratum paired-photo procedure for all 135 cells."""
    require(values.ndim == 2 and values.shape[1] == len(targets) == len(labels),
            "Bootstrap input dimensions differ")
    require(np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(),
            "Bootstrap correctness must lie in [0, 1]")
    positive = targets == 1
    dogs = (~positive) & (labels >= 151) & (labels <= 268)
    strata = [np.flatnonzero(labels == c) for c in range(281, 286)]
    strata += [np.flatnonzero(dogs), np.flatnonzero(~positive & ~dogs)]
    require(all(len(s) for s in strata)
            and np.array_equal(np.sort(np.concatenate(strata)), np.arange(len(targets))),
            "The seven source-label strata must partition validation")
    weights = np.where(positive, .5 / positive.sum(), .5 / (~positive).sum())
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(values)), dtype=np.float64)
    for start in range(0, repeats, 64):
        count = min(64, repeats - start)
        sampled = np.zeros((count, len(targets)), dtype=np.float64)
        for row in range(count):
            for stratum in strata:
                chosen = rng.choice(stratum, size=len(stratum), replace=True)
                sampled[row] += np.bincount(chosen, minlength=len(targets))
        draws[start:start + count] = (sampled * weights) @ values.T
    return values @ weights, draws, [len(s) for s in strata]


def read_history(folder, result):
    if (folder / "history.json").is_file():
        path = folder / "history.json"
        history = read(path)
    else:
        path = folder / "history.jsonl"
        history = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(sha(path) == result["files_sha256"][path.name], f"History hash differs in {folder}")
    return history


def collect(args):
    cache_receipt, _, source_ids, source_labels, folds = verify_cache(args.cache)
    ids = folds["tune"]
    labels = source_labels[np.searchsorted(source_ids, ids)]
    targets = np.isin(labels, range(281, 286)).astype(np.int64)
    require((int(targets.sum()), len(targets)) == (1997, 5996), "Validation composition differs")
    ownership_path = ROOT / "experiments/equalized_300/ownership.json"
    ownership = read(ownership_path)
    sources = source_hashes()
    require(sources == ownership["source_sha256"], "Frozen training sources changed")
    reused = read(ROOT / "reports/equalized_300_20261115/windows-reuse-audit.json")
    require(reused["complete"] and len(reused["runs"]) == 12, "Historical reuse audit is incomplete")
    old_bindings = {row["run"]: row for row in reused["runs"]}
    directories = {"windows": args.fresh_work, "mac": args.mac_work}
    for host, folder in directories.items():
        queue = read(folder / f"{host}-queue-complete.json")
        expected = {name for name, owner in ownership["runs"].items() if owner == host}
        require(queue["complete"] and set(queue["runs"]) == expected
                and queue["ownership_sha256"] == sha(ownership_path), f"{host} queue is incomplete")
    run_rows, epoch_rows, prediction_bindings = [], [], []
    correctness, orders = {}, {}
    for cfg in grid():
        name, architecture, n, seed = (cfg[k] for k in ("name", "architecture", "train_size", "seed"))
        historical = architecture in REUSED
        host = "historical_cuda" if historical else ownership["runs"][name]
        folder = (args.historical_work if historical else directories[host]) / "runs" / name
        result_path = folder / "result.json"
        result = read(result_path)
        actual_cfg = result["config"]
        for key in ("name", "architecture", "train_size", "seed", "epochs", "horizon"):
            require(actual_cfg[key] == cfg[key], f"Configuration mismatch for {name}/{key}")
        require(actual_cfg.get("batch_size", actual_cfg.get("batch")) == 64
                and actual_cfg.get("image_size", actual_cfg.get("size")) == 224,
                f"Batch/input mismatch for {name}")
        require(result["complete"] and result["scratch"] and result["trained_epochs"] == 300
                and result["image_presentations"] == n * 300
                and result["optimizer_updates"] == math.ceil(n / 64) * 300,
                f"Incomplete run {name}")
        if historical:
            require(sha(result_path) == old_bindings[name]["result_sha256"], f"Historical result changed for {name}")
        else:
            require(result["inputs"]["sources"] == sources
                    and result["inputs"]["cache_receipt_sha256"] == sha(args.cache / "receipt.json")
                    and result["inputs"]["ownership_sha256"] == sha(ownership_path),
                    f"Fresh provenance changed for {name}")
        history = read_history(folder, result)
        require([row["epoch"] for row in history] == list(range(1, 301)), f"Missing epochs in {name}")
        if (n, seed) not in orders:
            train = folds[f"train_{n}"]
            train_labels = source_labels[np.searchsorted(source_ids, train)]
            orders[n, seed] = epoch_hashes(train, np.isin(train_labels, range(281, 286)), seed)
        for row, digest in zip(history, orders[n, seed]):
            require(row["training_ID_order_sha256"] == digest
                    and row["coverage_rows"] == row["coverage_unique"] == n
                    and row["steps"] == math.ceil(n / 64), f"Coverage/order mismatch in {name}")
        require([look["epoch"] for look in result["looks"]] == list(LOOKS), f"Validation looks differ in {name}")
        looks = {}
        for look in result["looks"]:
            path = folder / look["prediction_path"]
            require(sha(path) == look["prediction_sha256"] == result["files_sha256"][path.name],
                    f"Prediction hash differs for {name}/{look['epoch']}")
            with np.load(path, allow_pickle=False) as arrays:
                require(np.array_equal(arrays["raw_ids"], ids)
                        and np.array_equal(arrays["targets"], targets)
                        and np.array_equal(arrays["source_labels"], labels), f"Validation rows differ in {name}")
                logits, scores = arrays["logits"], arrays["scores"]
                require(logits.dtype == np.float32 and logits.shape == (5996, 2)
                        and np.isfinite(logits).all() and np.isfinite(scores).all(), f"Invalid predictions in {name}")
                shifted = logits.astype(np.float64) - logits.max(1, keepdims=True)
                exp = np.exp(shifted)
                require(np.allclose(scores, exp[:, 1] / exp.sum(1), atol=1e-6, rtol=0)
                        and np.array_equal(arrays["predictions"], logits.argmax(1)), f"Score/decision mismatch in {name}")
                metrics = numpy_metrics(logits, targets, scores)
                reported = canonical_metrics(look["metrics"])
                for key in METRICS:
                    tolerance = max(2e-6, abs(metrics[key]) * 2e-6) if key == "cross_entropy" else 1e-12
                    require(abs(metrics[key] - reported[key]) <= tolerance, f"Metric mismatch in {name}/{key}")
                correct = (logits.argmax(1) == targets).astype(np.float64)
            looks[look["epoch"]] = reported
            correctness[name, look["epoch"]] = correct
            prediction_bindings.append({"run": name, "epoch": look["epoch"], "sha256": sha(path)})
        chosen = max(LOOKS, key=lambda epoch: looks[epoch]["balanced_accuracy"])
        require(chosen == result["best"]["epoch"], f"Earliest-best selection differs for {name}")
        for row in history:
            epoch_rows.append({"run": name, "architecture": architecture, "train_size": n, "seed": seed,
                               "epoch": row["epoch"], "weighted_train_loss": row["weighted_train_loss"],
                               "train_seconds": row["train_s"], "elapsed_seconds": row["elapsed_s"],
                               **({f"validation_{k}": v for k, v in looks[row["epoch"]].items()}
                                  if row["epoch"] in looks else {})})
        run_rows.append({"name": name, "architecture": architecture, "train_size": n, "seed": seed,
                         "host": host, "parameters": result["parameters"], "elapsed_seconds": result["elapsed_s"],
                         "optimizer_updates": result["optimizer_updates"], "image_presentations": result["image_presentations"],
                         "result_sha256": sha(result_path), "best_epoch": chosen,
                         "best_checkpoint_sha256": result["best"]["checkpoint_sha256"],
                         "epoch300_checkpoint_sha256": result["files_sha256"]["model-e0300.pt"],
                         "best_metrics": looks[chosen], "epoch300_metrics": looks[300], "looks": looks,
                         "environment": result["inputs"].get("environment", {
                             "device": "cuda", "historical": True, "precision": "bf16",
                             "torch": result.get("torch_version"), "gpu": result.get("cuda_gpu")})})
        print(json.dumps({"verified_run": name, "complete": len(run_rows), "target": 54}), flush=True)
    seed_rows, group_rows, values = [], [], []
    lookup = {(r["architecture"], r["train_size"], r["seed"]): r for r in run_rows}
    for architecture in ARCHITECTURES:
        for n in SIZES:
            for milestone in MILESTONES:
                per_seed, photo_values = [], []
                for seed in SEEDS:
                    run = lookup[architecture, n, seed]
                    epochs = range(milestone - 2, milestone + 1)
                    metrics = {key: float(np.mean([run["looks"][e][key] for e in epochs])) for key in METRICS}
                    row = {"architecture": architecture, "train_size": n, "seed": seed,
                           "milestone": milestone, **metrics}
                    seed_rows.append(row)
                    per_seed.append(row)
                    photo_values.append(np.mean([correctness[run["name"], e] for e in epochs], axis=0))
                group_rows.append({"architecture": architecture, "train_size": n, "milestone": milestone,
                                   **{key: float(np.mean([row[key] for row in per_seed])) for key in METRICS},
                                   "seed42_balanced_accuracy": per_seed[0]["balanced_accuracy"],
                                   "seed123_balanced_accuracy": per_seed[1]["balanced_accuracy"]})
                values.append(np.mean(photo_values, axis=0))
    point, draws, strata = bootstrap_primary(np.stack(values), targets, labels, args.bootstrap_repetitions)
    for index, row in enumerate(group_rows):
        require(abs(point[index] - row["balanced_accuracy"]) < 1e-12, "Photo/scalar primary means differ")
        row["photo_ci95_low"], row["photo_ci95_high"] = np.quantile(draws[:, index], [.025, .975]).tolist()
    payload = {"complete": True, "generated_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "54 fixed trained pipelines on the previously reused 5,996-image validation fold",
               "runs": run_rows, "groups": group_rows, "per_seed": seed_rows,
               "verification": {"runs": 54, "epoch_orders": 16200, "prediction_sets": len(prediction_bindings),
                                "prediction_rows": len(prediction_bindings) * 5996,
                                "prediction_bindings": prediction_bindings, "source_sha256": sources,
                                "cache_receipt_sha256": sha(args.cache / "receipt.json"),
                                "pixel_sha256": cache_receipt["files"]["images.npy"]["sha256"],
                                "ownership_sha256": sha(ownership_path), "analysis_source_sha256": sha(__file__)},
               "bootstrap": {"repetitions": args.bootstrap_repetitions, "seed": 20261116,
                             "stratum_counts": strata, "shared_across_all_135_cells": True,
                             "interpretation": "Pointwise photo-bootstrap intervals conditional on this training draw and two fixed seeds. Seed uncertainty, multiplicity and fresh-test generalization are outside their scope.",
                             "registration": "The summary windows come from the frozen training protocol. This analysis implementation and bootstrap extension were written after training launch and partial outcomes, and are exploratory."}}
    return payload, epoch_rows, np.stack(values), draws, ids, labels


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(payload, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    colors = dict(zip(ARCHITECTURES, plt.get_cmap("tab10").colors))
    rows = payload["groups"]

    def finish(figure, name, handles, labels):
        figure.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.03), frameon=False)
        figure.tight_layout(rect=(0, .12, 1, 1))
        for suffix in ("pdf", "png"):
            figure.savefig(output / f"{name}.{suffix}", dpi=240)
        plt.close(figure)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    for ax, n in zip(axes, SIZES):
        for architecture in ARCHITECTURES:
            selected = [r for r in rows if r["architecture"] == architecture and r["train_size"] == n]
            ax.plot(MILESTONES, [100 * r["balanced_accuracy"] for r in selected], marker="o",
                    ms=3, color=colors[architecture], label=LABELS[architecture])
        ax.set(title=f"{n:,} training photos", xlabel="Epoch ending the three-look window", xticks=MILESTONES)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Validation balanced accuracy (%)")
    finish(fig, "epoch_windows", *axes[0].get_legend_handles_labels())

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9))
    for ax, metric, title in zip(axes, ("balanced_accuracy", "cat_recall", "cat_precision"),
                                 ("Balanced accuracy", "Cat recall", "Cat precision")):
        for architecture in ARCHITECTURES:
            selected = [r for r in rows if r["architecture"] == architecture and r["milestone"] == 300]
            ax.plot(SIZES, [100 * r[metric] for r in selected], marker="o", ms=3,
                    color=colors[architecture], label=LABELS[architecture])
        ax.set(title=f"{title} at the epoch-300 window", xlabel="Distinct training photos", ylabel=f"{title} (%)")
        ax.set_xscale("log")
        ax.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.2)
    finish(fig, "data_scaling", *axes[0].get_legend_handles_labels())

    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    for ax, n in zip(axes, SIZES):
        for index, architecture in enumerate(ARCHITECTURES):
            row = next(r for r in rows if r["architecture"] == architecture and r["train_size"] == n and r["milestone"] == 300)
            ax.plot([100 * row["seed42_balanced_accuracy"], 100 * row["seed123_balanced_accuracy"]],
                    [index, index], color=colors[architecture], lw=1.5)
            ax.scatter(100 * row["seed42_balanced_accuracy"], index, color=colors[architecture], marker="o", s=25)
            ax.scatter(100 * row["seed123_balanced_accuracy"], index, color=colors[architecture], marker="x", s=30)
        ax.set(title=f"{n:,} photos", xlabel="Window balanced accuracy (%)")
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(9), [LABELS[a] for a in ARCHITECTURES])
    axes[0].invert_yaxis()
    fig.suptitle("Two fixed training seeds • circles 42 • crosses 123", fontsize=12)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"seed_sensitivity.{suffix}", dpi=240)
    plt.close(fig)


def write_report(payload, output):
    rows = payload["groups"]
    text = ["# Matched nine-model results", "", "All values below use the reused 5,996-photo validation fold.", "",
            "Each primary value averages epochs 298, 299, and 300 within each seed and then averages seeds 42 and 123.", "",
            "| Model | 5,000 photos | 10,000 photos | 19,994 photos |", "| --- | ---: | ---: | ---: |"]
    tex = [r"\begin{tabular}{lrrr}", r"\hline", r"Model & 5,000 & 10,000 & 19,994 \\", r"\hline"]
    for architecture in ARCHITECTURES:
        points = [next(r for r in rows if r["architecture"] == architecture and r["train_size"] == n and r["milestone"] == 300)
                  for n in SIZES]
        cells = [f"{100 * r['balanced_accuracy']:.2f}%" for r in points]
        text.append("| " + " | ".join([LABELS[architecture], *cells]) + " |")
        tex.append(LABELS[architecture] + " & " + " & ".join(f"{100 * r['balanced_accuracy']:.2f}" for r in points) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    text += ["", "![Epoch windows](epoch_windows.png)", "", "![Data scaling](data_scaling.png)", "",
             "![Individual seeds](seed_sensitivity.png)", "", "## Reading these results", "",
             "The CSV supplement gives every seed, metric, and milestone. The full JSON also records each selected-best checkpoint and the exact epoch-300 score.", "",
             f"Photo-bootstrap intervals use {payload['bootstrap']['repetitions']:,} shared resamples within five cat primary classes, one dog stratum, and one other-negative stratum. They condition on the two trained seeds and the fixed training draw. The implementation was prepared after launch and partial outcomes.", "",
             "The comparison uses one reused validation fold. Recipes and hardware differ across some architectures. Distinct training photos, image presentations, optimizer updates, parameters, and runtime are reported separately in run_inventory.csv. These observations describe the tested pipelines.", "",
             "A high selected-best score uses the same validation fold for selection and measurement. The fixed-window table supplies the primary endpoint requested in the protocol.", ""]
    (output / "README.md").write_text("\n".join(text), encoding="utf-8")
    (output / "primary_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def run(args):
    require(args.bootstrap_repetitions >= 100, "At least 100 bootstrap draws are needed")
    destination = args.output.resolve()
    require(not destination.exists(), "Use a fresh output directory to preserve the prior analysis")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload, epochs, values, draws, ids, labels = collect(args)
    stage = Path(tempfile.mkdtemp(prefix=".analysis-", dir=destination.parent))
    save(stage / "results.json", payload)
    write_csv(stage / "per_seed_windows.csv", payload["per_seed"])
    write_csv(stage / "primary_windows.csv", payload["groups"])
    write_csv(stage / "epoch_history.csv", epochs)
    inventory = [{k: v for k, v in row.items() if k not in ("looks", "best_metrics", "epoch300_metrics", "environment")}
                 for row in payload["runs"]]
    write_csv(stage / "run_inventory.csv", inventory)
    endpoint = [{"run": r["name"], "kind": kind, "epoch": r["best_epoch"] if kind == "selected_best" else 300,
                 **r["best_metrics" if kind == "selected_best" else "epoch300_metrics"]}
                for r in payload["runs"] for kind in ("selected_best", "epoch_300")]
    write_csv(stage / "checkpoint_metrics.csv", endpoint)
    keys = np.asarray([f"{r['architecture']}_n{r['train_size']}_e{r['milestone']}" for r in payload["groups"]])
    np.savez_compressed(stage / "primary_photo_correctness.npz", correctness=values, raw_ids=ids, source_labels=labels, cell_keys=keys)
    np.savez_compressed(stage / "primary_bootstrap.npz", draws=draws, cell_keys=keys)
    plot(payload, stage)
    write_report(payload, stage)
    save(stage / "artifact_manifest.json", {"complete": True, "files_sha256": {
        p.name: sha(p) for p in sorted(stage.iterdir()) if p.is_file()}})
    stage.rename(destination)
    print(json.dumps({"analysis_complete": True, "output": str(destination), "runs": 54,
                      "prediction_sets": payload["verification"]["prediction_sets"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-work", type=Path, required=True)
    parser.add_argument("--mac-work", type=Path, required=True)
    parser.add_argument("--historical-work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    run(parser.parse_args())
