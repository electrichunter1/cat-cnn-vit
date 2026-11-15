"""Independently verify completed fresh runs against exact data and fixed schedules."""

import argparse
import hashlib
import math
from pathlib import Path
import subprocess

import numpy as np

from data.imagenet128 import FullCoverageBatches
from .data import read, save, sha, verify_cache
from .inventory import LOOKS, MILESTONES, grid, learning_rate
from .worker import ROOT, REUSED, source_hashes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_parity(ownership):
    sources = source_hashes()
    require(ownership["source_sha256"] == sources, "Frozen executable sources differ")
    for path, actual in sources.items():
        committed = subprocess.check_output(["git", "cat-file", "blob", f"HEAD:{path}"], cwd=ROOT)
        require(hashlib.sha256(committed).hexdigest() == actual, f"Worktree does not match Git blob: {path}")
    return sources


def assignments(ownership, host):
    cfgs = {entry["name"]: entry for entry in grid() if entry["architecture"] not in REUSED}
    runs = ownership["runs"]
    require(runs.keys() == cfgs.keys() and set(runs.values()) == {"windows", "mac"},
            "Assignments must include both hosts and cover all 42 fresh cells")
    return [cfg for name, cfg in cfgs.items() if runs[name] == host]


def epoch_hashes(train, targets, seed):
    sampler = FullCoverageBatches(targets, 64, seed=seed)
    rows = []
    for epoch in range(300):
        sampler.set_epoch(epoch)
        indices = np.concatenate(list(sampler))
        require(np.array_equal(np.sort(indices), np.arange(len(train))), "Sampler did not cover all unique rows")
        rows.append(hashlib.sha256(train[indices].astype("<i8").tobytes()).hexdigest())
    return rows


def calculate_predictions(path, tune, source_labels, tune_targets):
    with np.load(path, allow_pickle=False) as row:
        logits = row["logits"]
        require(logits.dtype == np.float32 and logits.shape == (len(tune), 2) and np.isfinite(logits).all(),
                f"Invalid raw logits: {path}")
        for key, expected in (("raw_ids", tune), ("source_labels", source_labels), ("targets", tune_targets)):
            require(np.array_equal(row[key], expected), f"Changed {key}: {path}")
        decisions = logits.argmax(axis=1)
        scores = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        require(np.array_equal(row["predictions"], decisions)
                and np.allclose(row["scores"], exp[:, 1] / exp.sum(axis=1), atol=1e-6, rtol=0),
                f"Prediction/logit inconsistency: {path}")
        recall = float(decisions[tune_targets].mean())
        specificity = float((decisions[~tune_targets] == 0).mean())
        return (recall + specificity) / 2, recall, specificity


def audit_fresh(work, portable, ownership_path, host):
    ownership = read(ownership_path)
    sources = source_parity(ownership)
    assigned = assignments(ownership, host)
    cache, _, ids, labels, folds = verify_cache(portable)
    cache_digest = sha(portable / "receipt.json")
    ownership_digest = sha(ownership_path)
    queue = read(work / f"{host}-queue-complete.json")
    require(queue["complete"] and queue["ownership_sha256"] == ownership_digest
            and set(queue["runs"]) == {cfg["name"] for cfg in assigned}
            and len(queue["runs"]) == len(assigned), "Queue is incomplete or changed")
    tune = folds["tune"]
    tune_source = labels[np.searchsorted(ids, tune)]
    tune_targets = (281 <= tune_source) & (tune_source <= 285)
    orders = {}
    audited = []
    for cfg in assigned:
        name, n, seed = cfg["name"], cfg["train_size"], cfg["seed"]
        run = work / "runs" / name
        result = read(run / "result.json")
        info = result["inputs"]
        require(result["complete"] and result["scratch"] and result["no_confirmation_or_official_test_access"]
                and result["epochs"] == result["trained_epochs"] == 300 and result["image_presentations"] == 300 * n
                and cfg == result["config"] == info["config"] and info == read(run / "inputs.json"),
                f"Incomplete or wrong result: {name}")
        require(info["ownership_sha256"] == ownership_digest and info["cache_receipt_sha256"] == cache_digest
                and info["sources"] == sources and info["environment"]["device"] == ("cuda" if host == "windows" else "mps"),
                f"Changed binding/device: {name}")
        steps = math.ceil(n / 64)
        require(result["optimizer_updates"] == 300 * steps, f"Optimizer step count changed: {name}")
        manifest = result["files_sha256"]
        expected = {"best.pt", "history.json", "last.pt", "last-ack.json"}
        expected.update(f"predictions-e{epoch:04d}.npz" for epoch in LOOKS)
        expected.update(f"model-e{epoch:04d}.pt" for epoch in MILESTONES)
        require(manifest.keys() == expected, f"Missing or unexpected artifacts: {name}")
        for artifact, digest in manifest.items():
            require(sha(run / artifact) == digest, f"SHA mismatch: {name}/{artifact}")
        require(read(run / "last-ack.json") == {"epoch": 300, "checkpoint_sha256": manifest["last.pt"]},
                f"Endpoint was not acknowledged: {name}")
        order_key = n, seed
        if order_key not in orders:
            train = folds[f"train_{n}"]
            train_source = labels[np.searchsorted(ids, train)]
            orders[order_key] = epoch_hashes(train, (281 <= train_source) & (train_source <= 285), seed)
        timeline = read(run / "history.json")
        require([row["epoch"] for row in timeline] == list(range(1, 301)), f"Missing epochs: {name}")
        for epoch, row in enumerate(timeline, start=1):
            require(row["coverage_rows"] == row["coverage_unique"] == n and row["steps"] == steps
                    and row["global_steps"] == epoch * steps and row["train_s"] > 0
                    and math.isfinite(row["weighted_train_loss"]) and math.isfinite(row["elapsed_s"])
                    and row["training_ID_order_sha256"] == orders[order_key][epoch - 1]
                    and abs(row["lr"] - learning_rate(cfg, epoch - 1, steps - 1, steps)) < 1e-14
                    and (row["tune"] is not None) == (epoch in LOOKS), f"Invalid epoch coverage/schedule: {name}/{epoch}")
        looks = result["looks"]
        require([look["epoch"] for look in looks] == list(LOOKS), f"Changed validation looks: {name}")
        for look in looks:
            epoch = look["epoch"]
            artifact = f"predictions-e{epoch:04d}.npz"
            require(look["prediction_path"] == artifact and look["prediction_sha256"] == manifest[artifact]
                    and look["metrics"] == timeline[epoch - 1]["tune"], f"Unbound look: {name}/{epoch}")
            ba, recall, specificity = calculate_predictions(run / artifact, tune, tune_source, tune_targets)
            expected_metrics = {"balanced_accuracy": ba, "cat_recall": recall, "not_cat_recall": specificity}
            require(all(abs(value - look["metrics"][key]) < 1e-12 for key, value in expected_metrics.items()),
                    f"Incorrect balanced accuracy or class recall: {name}/{epoch}")
        selected = max(looks, key=lambda row: row["metrics"]["balanced_accuracy"])
        require(result["best"]["epoch"] == selected["epoch"]
                and result["best"]["checkpoint_sha256"] == manifest["best.pt"]
                and result["best"]["balanced_accuracy"] == selected["metrics"]["balanced_accuracy"],
                f"Invalid earliest-best checkpoint: {name}")
        audited.append({"config": cfg, "result_sha256": sha(run / "result.json"),
                        "best_checkpoint_sha256": manifest["best.pt"], "best_epoch": selected["epoch"],
                        "epoch300_checkpoint_sha256": manifest["model-e0300.pt"],
                        "optimizer_updates": result["optimizer_updates"], "parameters": result["parameters"],
                        "validation_rows": len(tune), "verified_epoch_orders": len(timeline),
                        "environment": info["environment"], "elapsed_s": result["elapsed_s"],
                        "looks": [{"epoch": row["epoch"], **row["metrics"]} for row in looks],
                        "milestone_last_three_BA": {
                            str(m): sum(row["metrics"]["balanced_accuracy"] for row in looks
                                        if m - 2 <= row["epoch"] <= m) / 3
                            for m in MILESTONES}})
    return {"complete": True, "host": host, "runs": audited, "assignment_sha256": ownership_digest,
            "cache_receipt_sha256": cache_digest, "pixel_sha256": cache["files"]["images.npy"]["sha256"],
            "source_sha256": sources, "queue_sha256": sha(work / f"{host}-queue-complete.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--ownership", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prelaunch", action="store_true")
    parser.add_argument("--host", choices=("mac", "windows"), default="windows")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.prelaunch:
        current = read(args.ownership)
        source = source_parity(current)
        verified = assignments(current, args.host)
        save(args.output, {"complete": True, "run_names": [cfg["name"] for cfg in verified],
                           "source_sha256": source, "ownership_sha256": sha(args.ownership)})
    else:
        save(args.output, audit_fresh(args.work, args.cache, args.ownership, args.host))
