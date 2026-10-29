"""Replay all eight completed full-frame checkpoints on all official rows.

Writes prediction_replay_v1 receipts for the independent strict verifier.
No training, threshold tuning or partial-run certification is performed.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from data.imagenet128 import CachedImages
from data.imagenet_fullframe import atomic_json
from data.imagenet_fullframe_source import DEFAULT_DATA, DATASET
from evaluation.benchmark_fullframe_gpu import close_loader
from evaluation.imagenet_explain import load_predictions
from evaluation.verify_imagenet_scale_results import (
    CAT_CLASSES, discover_runs, load_approved_protocol, require, sha256,
    verify_data, verify_run, verify_replay_receipt,
)
from models.execution import checkpoint_execution
from training.imagenet_scale import evaluate, executable_source_receipt, keep_windows_awake, load_protocol, make_loader
from training.train import load_checkpoint


@contextmanager
def replay_logit_guard(model):
    """Validate raw outputs before the evaluator can compute loss or scores."""
    checked = {"batches_checked": 0, "all_finite": False, "dtype": "float32",
               "shape": "[batch,2]", "validation_point": "before loss, softmax and argmax"}

    def validate(_model, inputs, logits):
        require(isinstance(logits, torch.Tensor) and logits.dtype == torch.float32,
                "Replay raw logits must be a float32 tensor")
        require(bool(inputs) and isinstance(inputs[0], torch.Tensor) and inputs[0].ndim > 0
                and inputs[0].shape[0] > 0 and logits.shape == (inputs[0].shape[0], 2),
                "Replay raw logits must have expected [batch,2] shape")
        require(bool(torch.isfinite(logits).all()), "Replay raw logits must be finite before scoring")
        checked["batches_checked"] += 1
        checked["all_finite"] = True

    handle = model.register_forward_hook(validate)
    try:
        yield checked
        require(checked["batches_checked"] > 0, "Replay must validate at least one raw-logit batch")
    finally:
        handle.remove()


def compare_live_predictions(saved, live, source_labels):
    """Compare actual raw-logit decisions, including softmax rounding cases."""
    count = len(source_labels)
    require(count > 0 and set(saved) == set(range(count)), "Saved predictions must cover every official row")
    arrays = {key: np.asarray(live[key]) for key in ("row", "target", "prediction", "cat_score")}
    require(all(a.shape == (count,) for a in arrays.values()), "Live arrays must cover every official row")
    require(np.array_equal(arrays["row"], np.arange(count)), "Live predictions must retain official row order")
    targets = np.isin(source_labels, CAT_CLASSES).astype(np.int64)
    require(np.array_equal(arrays["target"], targets), "Live binary targets differ from official source labels")
    require(arrays["prediction"].dtype.kind in "iu" and np.isin(arrays["prediction"], (0, 1)).all(), "Live raw-logit decisions must be binary integers")
    require(np.isfinite(arrays["cat_score"]).all() and ((arrays["cat_score"] >= 0) & (arrays["cat_score"] <= 1)).all(), "Live scores must be finite probabilities")
    require(all(saved[i]["target"] == targets[i] for i in range(count)), "Saved targets differ from official source labels")
    expected_prediction = np.array([saved[i]["prediction"] for i in range(count)])
    expected_score = np.array([saved[i]["cat_score"] for i in range(count)])
    require(np.isin(expected_prediction, (0, 1)).all() and np.isfinite(expected_score).all()
            and ((expected_score >= 0) & (expected_score <= 1)).all(), "Saved predictions/scores are invalid")
    disagreements = np.flatnonzero(arrays["prediction"] != expected_prediction)
    errors = np.abs(arrays["cat_score"].astype(float) - expected_score)
    maximum = float(errors.max())
    return {"rows": count, "all_rows_in_order": True,
            "prediction_disagreements": len(disagreements), "max_score_abs_error": maximum,
            "first_disagreement_indices": disagreements[:20].tolist(),
            "maximum_score_error_index": int(errors.argmax()),
            "passed": bool(not len(disagreements) and maximum <= 2e-5)}


def run_artifact_hashes(folders):
    names = ("config.json", "history.jsonl", "result.json", "best.pt", "last.pt", "test-predictions.csv")
    return {str(folder / name): sha256(folder / name) for folder in folders.values() for name in names}


def finalize_replay(report, folders, artifact_hashes, protocol_path, protocol_hash, data, source_receipt, output):
    require(sha256(protocol_path) == protocol_hash and executable_source_receipt()["code_sha256"] == source_receipt["code_sha256"],
            "Protocol or executable code changed during replay")
    require(run_artifact_hashes(folders) == artifact_hashes, "A preflight run artifact changed during replay")
    load_protocol(protocol_path, data, require_approval=True)
    report.update(passed=True, complete=True, completed_at_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing replay receipts; choose a new output path")
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    if platform.system() != "Windows" or not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5070 Ti":
        raise RuntimeError("All-row replay requires the assigned Windows RTX 5070 Ti")
    load_protocol(args.protocol, args.data, require_approval=True)
    protocol, protocol_hash = load_approved_protocol(args.protocol)
    require(protocol["dataset"] == DATASET, "This replay command is for the corrected original-photo experiment")
    folders = discover_runs(args.runs)
    source_receipt = executable_source_receipt()
    evidence = verify_data(args.data, protocol)
    labels = evidence["source_labels"]
    # Verify all completed histories/checkpoints/CSVs first, without calling this
    # preflight a final audit: the independent final audit also requires replay.
    artifact_hashes = run_artifact_hashes(folders)
    for folder in folders.values():
        verify_run(folder, protocol, protocol_hash, evidence, require_replay=False)
    require(run_artifact_hashes(folders) == artifact_hashes, "Run artifacts changed during replay preflight")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    report = {"schema_version": "prediction_replay_v1", "runs": [], "passed": False, "complete": False,
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.system(),
              "host": platform.node(), "gpu": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
              "cuda_version": torch.version.cuda,
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
              "source_receipt": source_receipt, "input_data_audit": evidence["receipt"],
              "run_artifact_sha256": artifact_hashes,
              "scope": "Fresh FP32 CUDA forwards on every official validation row for every selected full-frame checkpoint. Saved raw-logit argmax decisions must agree exactly; score tolerance remains2e-5. This receipt certifies replay; run selection/metrics also require the separate strict final verifier."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, report)
    dataset = CachedImages(args.data / "cache", "validation", np.arange(50000, dtype=np.int64))
    loader = make_loader(dataset, protocol["batch_size"], args.workers)
    try:
        with keep_windows_awake():
            for (name, size), folder in sorted(folders.items(), key=lambda item: (item[0][1], item[0][0])):
                checkpoint_path, predictions_path = folder / "best.pt", folder / "test-predictions.csv"
                checkpoint_hash, predictions_hash = sha256(checkpoint_path), sha256(predictions_path)
                require(checkpoint_hash == artifact_hashes[str(checkpoint_path)]
                        and predictions_hash == artifact_hashes[str(predictions_path)], "Preflight checkpoint/CSV changed before replay")
                saved = load_predictions(predictions_path, labels)
                model, checkpoint = load_checkpoint(checkpoint_path, torch.device("cuda"))
                require(checkpoint["model_config"]["name"] == name, "Replay checkpoint architecture differs")
                if name == "cnn":
                    model.to(memory_format=torch.channels_last)
                try:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with checkpoint_execution(checkpoint), replay_logit_guard(model) as logit_validation:
                        _, live = evaluate(model, loader, torch.device("cuda"), channels_last=name == "cnn")
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                finally:
                    del model
                record = {"model": name, "training_images": size,
                          "checkpoint_sha256": checkpoint_hash, "predictions_sha256": predictions_hash,
                          "protocol_sha256": protocol_hash,
                          "input_images_sha256": evidence["cache_sha256"]["validation-images.npy"],
                          "source_labels_sha256": evidence["cache_sha256"]["validation-labels.npy"],
                          "device": "cuda", "decision_rule": "raw_logit_argmax",
                          "execution_semantics": checkpoint.get("execution_semantics"),
                          "raw_logit_validation": logit_validation,
                          "evaluation_seconds": seconds, "batch_size": protocol["batch_size"],
                          "workers": args.workers, **compare_live_predictions(saved, live, labels)}
                require(sha256(checkpoint_path) == checkpoint_hash and sha256(predictions_path) == predictions_hash,
                        "Replay checkpoint/predictions changed during inference")
                report["runs"].append(record)
                atomic_json(args.output, report)
                require(record["passed"], f"Live CUDA prediction replay failed: {name}/{size}")
                verify_replay_receipt(record, {"rows": 50000}, execution_semantics=protocol["execution_semantics"])
                print(json.dumps({"model": name, "training_images": size, "rows": record["rows"],
                                  "prediction_disagreements": record["prediction_disagreements"],
                                  "max_score_abs_error": record["max_score_abs_error"]}), flush=True)
    finally:
        close_loader(loader)
    finalize_replay(report, folders, artifact_hashes, args.protocol, protocol_hash, args.data, source_receipt, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
