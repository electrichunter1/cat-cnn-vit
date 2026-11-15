"""Rebind the twelve completed 300-epoch runs to their published evidence and local weights."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from windows_export_cache import sha

PUBLIC = Path("reports/long_horizon_vit_20261029")
LONG = Path("work/long-horizon-vit-20261029")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def audit(root, published, plan, transfer):
    work = root / LONG
    data_receipt = read(transfer / "receipt.json")
    require(sha(work / "folds.npz") == plan["folds_sha256"] == sha(transfer / "folds.npz"), "Fold parity")
    require(sha(work / "data-ready.json") == data_receipt["historical_long_horizon_data_ready"]["sha256"],
            "Historical input binding")
    for name in ("data-ready.json", "protocol.json"):
        require(sha(work / name) == sha(published / name), f"Published parity: {name}")
    for filename in ("long_train.py", "common.py"):
        require(sha(work / filename) == sha(published / (filename + ".txt")), f"Source parity: {filename}")

    quality_path = published / "training-receipts/quality-runs-complete.json"
    replay_path = published / "selected-checkpoint-replay/complete.json"
    quality = read(quality_path)
    replay = read(replay_path)
    publications = read(published / "artifact-audit.json")
    require(quality["complete"] and replay["complete"] and replay["passed"] and publications["passed"],
            "Prior quality/replay/audit incomplete")
    jobs = {entry["config"]["name"]: entry for entry in quality["runs"]}
    replays = {entry["config"]["name"]: entry for entry in replay["runs"]}
    inventory = {entry["name"]: entry for entry in plan["inventory"]
                 if entry["architecture"] in {"deit_tiny", "efficientnet_b0"}}
    require(len(inventory) == len(quality["runs"]) == len(replay["runs"]) == 12
            and jobs.keys() == replays.keys() == inventory.keys(), "Incomplete or duplicate inventory")

    sys.path.insert(0, str(root))
    from data.imagenet128 import FullCoverageBatches

    ids = np.load(transfer / "raw_ids.npy", allow_pickle=False)
    labels = np.load(transfer / "source_labels.npy", allow_pickle=False)
    with np.load(transfer / "folds.npz", allow_pickle=False) as array:
        folds = {name: array[name] for name in array.files}
    tune = folds["tune"]
    tune_source = labels[np.searchsorted(ids, tune)]
    tune_y = (281 <= tune_source) & (tune_source <= 285)
    orders = {}
    evidence = []
    for name, job in jobs.items():
        print(f"Auditing {name}", flush=True)
        cfg = job["config"]
        row = inventory[name]
        for key in ("architecture", "train_size", "seed", "epochs", "horizon", "interpolation"):
            require(cfg[key] == row[key], f"{name}: changed {key}")
        require(cfg["batch"] == row["batch_size"] and cfg["size"] == row["image_size"], f"{name}: shape/batch")
        folder = work / "runs" / name
        result_path = folder / "result.json"
        result = read(result_path)
        require(job["result_sha256"] == sha(result_path) == sha(published / "run-metadata" / name / "result.json"),
                f"{name}: result binding")
        require(result["complete"] is True and result["config"] == result["inputs"]["config"] == cfg
                and result["scratch"] is True and result["trained_epochs"] == cfg["epochs"]
                and result["weight_kind"] == "raw" and result["no_confirmation_or_official_test_access"] is True,
                f"{name}: provenance")
        require(result["inputs"]["provenance_hash"] == sha(work / "data-ready.json")
                and result["inputs"]["trainer_sha256"] == sha(work / "long_train.py"), f"{name}: source binding")
        for filename, digest in result["files_sha256"].items():
            require(Path(filename).name == filename and filename not in {".", ".."}, "Invalid artifact filename")
            require(sha(folder / filename) == digest, f"{name}: file {filename}")
        n, seed = cfg["train_size"], cfg["seed"]
        order_key = n, seed
        steps = math.ceil(n / cfg["batch"])
        require(result["optimizer_updates"] == steps * 300 and result["image_presentations"] == n * 300,
                f"{name}: optimizer or presentation count")
        if order_key not in orders:
            train = folds[f"train_{n}"]
            source = labels[np.searchsorted(ids, train)]
            sampler = FullCoverageBatches((281 <= source) & (source <= 285), 64, seed=seed)
            digests = []
            for epoch in range(300):
                sampler.set_epoch(epoch)
                batches = list(sampler)
                visited = train[np.concatenate(batches)]
                require(len(batches) == steps and len(visited) == len(np.unique(visited)) == n,
                        f"{name}: coverage reconstruction")
                digests.append(sha256(visited.astype("<i8").tobytes()).hexdigest())
            orders[order_key] = digests
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        require(len(history) == 300, f"{name}: missing epochs")
        for epoch, record in enumerate(history, start=1):
            require(record["epoch"] == epoch and record["coverage_rows"] == record["coverage_unique"] == n
                    and record["global_steps"] == epoch * steps
                    and record["training_ID_order_sha256"] == orders[order_key][epoch - 1], f"{name}: epoch {epoch}")
        look_epochs = [look["epoch"] for look in result["looks"]]
        require(look_epochs == plan["look_epochs"], f"{name}: look schedule")
        first_best = max(result["looks"], key=lambda look: look["metrics"]["balanced_accuracy"])
        require(result["best"]["epoch"] == first_best["epoch"], f"{name}: earliest best")
        rp = replays[name]
        receipt_name = rp["receipt_path"]
        replay_receipt = read(work / receipt_name)
        require(rp["receipt_sha256"] == sha(work / receipt_name) == sha(published / receipt_name),
                f"{name}: replay receipt bytes")
        require(replay_receipt["passed"] and replay_receipt["rows"] == len(tune)
                and replay_receipt["selected_epoch"] == first_best["epoch"]
                and replay_receipt["selected_result_sha256"] == job["result_sha256"]
                and replay_receipt["maximum_logit_error"] == replay_receipt["maximum_score_error"] == 0
                and replay_receipt["argmax_disagreements"] == 0
                and replay_receipt["selected_checkpoint_sha256"] == result["files_sha256"]["best.pt"]
                and replay_receipt["original_prediction_sha256"] == first_best["prediction_sha256"]
                and replay_receipt["raw_logit_proof"]["actual_batch_sizes"] == [64] * 93 + [44]
                and replay_receipt["raw_logit_proof"]["device"] == "cuda", f"{name}: replay proof")
        require(rp["prediction_sha256"] == sha(work / rp["prediction_path"]), f"{name}: replay payload")
        with np.load(work / rp["prediction_path"], allow_pickle=False) as replayed, np.load(
                 folder / first_best["prediction_path"], allow_pickle=False) as original:
            logits = replayed["logits"]
            require(logits.dtype == np.float32 and logits.shape == (len(tune), 2) and np.isfinite(logits).all()
                    and np.array_equal(logits, original["logits"])
                    and np.array_equal(replayed["raw_ids"], tune)
                    and np.array_equal(replayed["source_labels"], tune_source)
                    and np.array_equal(replayed["targets"], tune_y), f"{name}: replay numerical parity")
        endpoint = result["files_sha256"]["model-e0300.pt"]
        with np.load(folder / "predictions-e0300.npz", allow_pickle=False) as last:
            require(last["logits"].dtype == np.float32 and last["logits"].shape == (len(tune), 2)
                    and np.isfinite(last["logits"]).all() and np.array_equal(last["raw_ids"], tune), f"{name}: endpoint")
        evidence.append({
            "run": name, "config": cfg, "result_sha256": job["result_sha256"],
            "local_bindings_verified": len(result["files_sha256"]),
            "selected_epoch": first_best["epoch"],
            "selected_checkpoint_sha256": result["files_sha256"]["best.pt"],
            "epoch_300_checkpoint_sha256": endpoint,
            "epoch_300_predictions_sha256": result["files_sha256"]["predictions-e0300.npz"],
            "selected_replay_receipt_sha256": rp["receipt_sha256"],
            "full_coverage_verified_epochs": 300,
        })
    return {"complete": True, "historical_publication": "ae46039", "runs": evidence,
            "quality_manifest_sha256": sha(quality_path), "replay_manifest_sha256": sha(replay_path),
            "artifacts_audit_sha256": sha(published / "artifact-audit.json"), "folds_sha256": plan["folds_sha256"],
            "portable_cache_receipt_sha256": sha(transfer / "receipt.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_repo", type=Path)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    result = audit(arguments.historical_repo.resolve(), PUBLIC, read(Path(__file__).with_name("protocol.json")),
                   arguments.transfer)
    with arguments.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
