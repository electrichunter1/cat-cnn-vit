"""Independent CSV/count/pairwise-AUC and training-contract verification."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch


def recompute(target, predicted, score):
    target, predicted, score = np.asarray(target), np.asarray(predicted), np.asarray(score)
    tp = int(((target == 1) & (predicted == 1)).sum())
    tn = int(((target == 0) & (predicted == 0)).sum())
    fp = int(((target == 0) & (predicted == 1)).sum())
    fn = int(((target == 1) & (predicted == 0)).sum())
    positive, negative = score[target == 1], score[target == 0]
    wins = sum(float((negative < value).sum()) + .5 * float((negative == value).sum()) for value in positive)
    return {"accuracy": (tp + tn) / len(target),
            "balanced_accuracy": .5 * (tp / (tp + fn) + tn / (tn + fp)),
            "macro_f1": .5 * (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fp + fn, 1)),
            "cat_recall": tp / (tp + fn), "not_cat_recall": tn / (tn + fp),
            "roc_auc": wins / (len(positive) * len(negative)),
            "confusion_matrix": [[tn, fp], [fn, tp]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/imagenet128_scale_20261028"))
    parser.add_argument("--data", type=Path, default=Path("data/external/imagenet128"))
    parser.add_argument("--output", type=Path, default=Path("reports/imagenet128_scale_20261028/windows-prediction-verification.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    frozen = np.load(args.data / "cache/frozen-indices.npz", allow_pickle=False)
    expected_source = np.load(args.data / "cache/validation-labels.npy", mmap_mode="r", allow_pickle=False)
    verified, pairs = {}, {}
    for result_path in sorted(args.runs.glob("*/result.json")):
        folder = result_path.parent
        result = json.loads(result_path.read_text())
        config = json.loads((folder / "config.json").read_text())
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        if len(history) != config["epochs"]:
            raise ValueError("Incomplete epoch history")
        size = config["training_images"]
        if config["gpu"] != "NVIDIA GeForce RTX 5070 Ti" or not config["platform"].startswith("Windows"):
            raise ValueError("Run does not record the requested Windows NVIDIA GPU")
        milestones = [math.ceil(k * config["epochs"] / 10) for k in range(1, 11)]
        eligible = [row for row in history if row["selection_eligible"]]
        if [row["epoch"] for row in eligible] != milestones or any(row["validation"] is None for row in eligible):
            raise ValueError("Validation-selection opportunities differ from the frozen ten-look schedule")
        best = max(eligible, key=lambda row: row["validation"]["balanced_accuracy"])
        if best["epoch"] != result["selected_epoch"]:
            raise ValueError("Selected checkpoint violates validation-only/earliest-tie rule")
        for row in history:
            if not row["train"]["coverage_complete"] or row["train"]["unique_ids_visited"] != size or row["train"]["images"] != size:
                raise ValueError("Full unique-epoch coverage contract failed")
        updates = sum(row["train"]["optimizer_steps"] for row in history)
        if updates != result["optimizer_updates"] or updates != config["epochs"] * math.ceil(size / config["protocol"]["batch_size"]):
            raise ValueError("Actual optimizer-update count differs")
        with (folder / "test-predictions.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        identities = np.array([int(row["index"]) for row in rows])
        source = np.array([int(row["source_label"]) for row in rows])
        target = np.array([int(row["target"]) for row in rows])
        predicted = np.array([int(row["prediction"]) for row in rows])
        scores = np.array([float(row["cat_score"]) for row in rows])
        if not np.array_equal(identities, np.arange(50000)) or not np.array_equal(source, expected_source):
            raise ValueError("Official test rows/order/primary labels changed")
        if not np.array_equal(target, np.isin(source, (281, 282, 283, 284, 285)).astype(int)) or not np.isfinite(scores).all():
            raise ValueError("Binary mapping or scores invalid")
        for label, mask in (("natural_test", np.ones(50000, dtype=bool)), ("balanced_test", np.isin(identities, frozen["balanced_test"]))):
            recalculated = recompute(target[mask], predicted[mask], scores[mask])
            for metric, value in recalculated.items():
                if not np.allclose(value, result[label][metric], rtol=0, atol=1e-12):
                    raise ValueError(f"Independent metric mismatch: {folder.name}/{label}/{metric}")
        with (folder / "best.pt").open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != result["checkpoint_sha256"]:
                raise ValueError("Selected checkpoint hash changed")
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if saved["epoch"] != result["selected_epoch"] or type(saved["training_config"]["torch"]) is not str:
            raise ValueError("Selected checkpoint metadata/reload failed")
        order = [row["train"]["visited_id_order_sha256"] for row in history]
        if size in pairs and pairs[size] != order:
            raise ValueError("Architectures saw different per-epoch training identity orders")
        pairs[size] = order
        verified[folder.name] = {"passed": True, "updates": updates, "selected_epoch": result["selected_epoch"],
                                 "balanced_accuracy": result["balanced_test"]["balanced_accuracy"],
                                 "natural_balanced_accuracy": result["natural_test"]["balanced_accuracy"],
                                 "natural_roc_auc": result["natural_test"]["roc_auc"],
                                 "seconds": result["elapsed_seconds_including_validation_saving_test"]}
    report = {"completed_runs_verified": len(verified), "runs": verified,
              "method": "CSV confusion counts and direct positive-negative pair comparisons with half-credit ties; no reuse of training metric implementation",
              "raw_official_test_rows_preserved": 50000, "passed": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
