"""Gated selected-checkpoint validation replay, never training or new selection.

After all twelve runs and two independent code approvals:
  python replay_selected.py --attempt attempt-001
Tiny, score-free CPU checks: python replay_selected.py --self-test

replay-go.json requires approved, data_ready_sha256, replay_sha256,
quality_runs_complete_sha256, training_complete_sha256, source_sha256 (map of
common.py/long_train.py/run_study.py/replay_selected.py), and reviews (map of at
least two distinct review filenames to distinct hashes). Each review must have
passed=true, replay_code_go=true, the same data_ready_sha256 and source map.
"""
from pathlib import Path
import argparse
import gc
import json
import math
import os
import re
import time
import traceback

import numpy as np

from common import ROOT, W, OLD, sha, read, save, exp, data_for, config, make_model
from run_study import session


OUT = W / "selected-checkpoint-replay"
SIZES, SEEDS, ARCHES = (5000, 10000, 19994), (42, 123), ("deit_tiny", "efficientnet_b0")
LOOKS = tuple(sorted(set(range(10, 301, 10)) |
                     {m - d for m in (20, 50, 100, 200, 300) for d in (1, 2)}))
SOURCES = {"common.py", "long_train.py", "run_study.py", "replay_selected.py"}


def _save_new(path, value):
    path = Path(path)
    assert not path.exists(), f"Preserve existing replay artifact: {path}"
    assert not path.with_suffix(path.suffix + ".tmp").exists(), "Preserve interrupted publication"
    save(path, value)


def _copy_new(source, destination):
    destination = Path(destination)
    assert not destination.exists()
    with Path(source).open("rb") as src, destination.open("xb") as dst:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())


def _verify_inputs(bindings):
    for name, digest in bindings.items():
        assert sha(ROOT / name) == digest, f"Replay input changed: {name}"


def _validate_arrays(arrays, ids, targets, labels):
    rows = len(ids)
    assert len(np.unique(ids)) == rows
    for name, expected in (("raw_ids", ids), ("targets", targets), ("source_labels", labels)):
        value = arrays[name]
        assert value.shape == (rows,) and np.issubdtype(value.dtype, np.integer)
        assert np.array_equal(value, expected), f"Canonical {name} mismatch"
    z, scores, predictions = arrays["logits"], arrays["scores"], arrays["predictions"]
    assert z.dtype == np.float32 and z.shape == (rows, 2) and np.isfinite(z).all()
    assert scores.dtype == np.float32 and scores.shape == (rows,) and np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()
    assert predictions.shape == (rows,) and np.issubdtype(predictions.dtype, np.integer)
    assert np.isin(predictions, (0, 1)).all() and np.array_equal(predictions, z.argmax(1))
    assert np.isin(targets, (0, 1)).all()
    shifted = z.astype(np.float64) - z.max(1, keepdims=True)
    probability = np.exp(shifted)
    assert np.max(np.abs(probability[:, 1] / probability.sum(1) - scores)) <= 1e-6


def _compare(actual, expected):
    assert actual["logits"].shape == expected["logits"].shape
    logit_error = float(np.max(np.abs(actual["logits"].astype(np.float64) - expected["logits"].astype(np.float64))))
    score_error = float(np.max(np.abs(actual["scores"].astype(np.float64) - expected["scores"].astype(np.float64))))
    differences = int(np.count_nonzero(actual["predictions"] != expected["predictions"]))
    assert math.isfinite(logit_error) and math.isfinite(score_error)
    return {"maximum_logit_error": logit_error, "maximum_score_error": score_error,
            "argmax_disagreements": differences,
            "passed": bool(logit_error <= 1e-6 and score_error <= 1e-6 and differences == 0)}


def _preflight():
    # This is deliberately before any training result or prediction is opened.
    assert (W / "complete.json").exists() and (W / "quality-runs-complete.json").exists(), \
        "All twelve quality trajectories must complete before replay"
    gate = read(W / "replay-go.json")
    assert gate["approved"] is True
    assert gate["replay_sha256"] == sha(__file__)
    assert gate["data_ready_sha256"] == sha(W / "data-ready.json")
    assert gate["quality_runs_complete_sha256"] == sha(W / "quality-runs-complete.json")
    assert gate["training_complete_sha256"] == sha(W / "complete.json")
    source_map = gate["source_sha256"]
    assert SOURCES <= set(source_map)
    for name, digest in source_map.items():
        assert Path(name).name == name and name not in (".", "..")
        assert sha(W / name) == digest, name
    reviews = gate["reviews"]
    assert len(reviews) >= 2 and len(set(reviews.values())) == len(reviews), "Distinct approvals required"
    review_paths = [(W / name).resolve() for name in reviews]
    assert len(set(review_paths)) == len(review_paths)
    for (name, digest), path in zip(reviews.items(), review_paths):
        assert path.is_relative_to(W.resolve()) and sha(path) == digest
        review = read(path)
        assert review["passed"] is True and review["replay_code_go"] is True
        assert review["data_ready_sha256"] == gate["data_ready_sha256"]
        assert review["source_sha256"] == source_map

    protocol, ready = read(W / "protocol.json"), read(W / "data-ready.json")
    complete, quality = read(W / "complete.json"), read(W / "quality-runs-complete.json")
    assert complete["complete"] is True and quality["complete"] is True
    assert complete["quality_runs_sha256"] == gate["quality_runs_complete_sha256"]
    assert quality["data_ready_sha256"] == gate["data_ready_sha256"]
    assert quality["quality_go_sha256"] == sha(W / "quality-go.json")
    expected = [config(a, n, s) for n in SIZES for s in SEEDS for a in ARCHES]
    assert protocol["inventory"] == expected and len(expected) == 12
    assert len(quality["runs"]) == 12 and [r["config"] for r in quality["runs"]] == expected
    assert ready["protocol_sha256"] == sha(W / "protocol.json")
    assert ready["folds_sha256"] == sha(W / "folds.npz")

    bindings = {}

    def bind(path, digest=None):
        path = Path(path)
        actual = sha(path)
        if digest is not None:
            assert actual == digest, str(path)
        bindings[path.relative_to(ROOT).as_posix()] = actual

    for path in (W / "replay-go.json", W / "complete.json", W / "quality-runs-complete.json",
                 W / "data-ready.json", W / "protocol.json", W / "folds.npz", W / "quality-go.json"):
        bind(path)
    for name, digest in source_map.items():
        bind(W / name, digest)
    for name, digest in reviews.items():
        bind(W / name, digest)
    for path in (OLD / "selected-ids.npy", OLD / "selected-source-labels.npy"):
        bind(path, ready["frozen_files"][path.relative_to(ROOT).as_posix()])
    ids = np.load(OLD / "selected-ids.npy", allow_pickle=False)
    source_labels = np.load(OLD / "selected-source-labels.npy", mmap_mode="r", allow_pickle=False)
    with np.load(W / "folds.npz", allow_pickle=False) as folds:
        canonical_ids = folds["tune"].copy()
    assert len(canonical_ids) == len(np.unique(canonical_ids)) == 5996
    assert np.issubdtype(canonical_ids.dtype, np.integer)
    positions = np.searchsorted(ids, canonical_ids)
    assert np.array_equal(ids[positions], canonical_ids)
    canonical_labels = np.asarray(source_labels[positions])
    canonical_targets = np.isin(canonical_labels, range(281, 286)).astype(np.int64)

    runs = []
    for job in quality["runs"]:
        cfg = job["config"]
        folder = W / "runs" / cfg["name"]
        result_path = folder / "result.json"
        bind(result_path, job["result_sha256"])
        result = read(result_path)
        assert type(result["trained_epochs"]) is int and type(result["epochs"]) is int
        assert result["complete"] is True and result["trained_epochs"] == result["epochs"] == 300
        assert result["config"] == cfg and result["scratch"] is True and result["weight_kind"] == "raw"
        assert result["parameters"] == (5524802 if cfg["architecture"] == "deit_tiny" else 4010110)
        assert result["no_confirmation_or_official_test_access"] is True
        inputs = {"config": cfg, "provenance_hash": gate["data_ready_sha256"],
                  "trainer_sha256": source_map["long_train.py"], "look_epochs": list(LOOKS),
                  "milestones": [20, 50, 100, 200, 300]}
        assert result["inputs"] == inputs
        assert result["optimizer_updates"] == 300 * math.ceil(cfg["train_size"] / 64)
        assert type(result["optimizer_updates"]) is int
        for name in ("inputs.json", "config.json", "history.jsonl", "last-ack.json"):
            assert name in result["files_sha256"]
            bind(folder / name, result["files_sha256"][name])
        assert read(folder / "inputs.json") == inputs and read(folder / "config.json")["inputs"] == inputs
        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        assert [h["epoch"] for h in history] == list(range(1, 301))
        for history_row in history:
            assert history_row["steps"] == math.ceil(cfg["train_size"] / 64)
            assert history_row["global_steps"] == history_row["epoch"] * history_row["steps"]
            assert history_row["coverage_rows"] == history_row["coverage_unique"] == cfg["train_size"]
            if history_row["epoch"] not in LOOKS:
                assert history_row["tune"] is None and history_row["new_best"] is False
        looks = result["looks"]
        assert len(looks) == 40 and [look["epoch"] for look in looks] == list(LOOKS)
        best, score = None, -1.
        for look in looks:
            epoch, metrics = look["epoch"], look["metrics"]
            value = metrics["balanced_accuracy"]
            assert type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
            assert history[epoch - 1]["tune"] == metrics and look["weight_kind"] == "raw"
            improved = value > score
            assert look["new_best"] is improved and history[epoch - 1]["new_best"] is improved
            if improved:
                best, score = look, value
        assert best is not None and result["best"]["epoch"] == best["epoch"]
        assert result["best"]["balanced_accuracy"] == score and result["best"]["checkpoint_path"] == "best.pt"
        assert best["prediction_path"] == f'predictions-e{best["epoch"]:04d}.npz'
        prediction_path = folder / best["prediction_path"]
        checkpoint_path = folder / "best.pt"
        bind(checkpoint_path, result["best"]["checkpoint_sha256"])
        assert result["files_sha256"]["best.pt"] == result["best"]["checkpoint_sha256"]
        bind(prediction_path, best["prediction_sha256"])
        assert result["files_sha256"][best["prediction_path"]] == best["prediction_sha256"]
        bind(folder / f'look-e{best["epoch"]:04d}.json', result["files_sha256"][f'look-e{best["epoch"]:04d}.json'])
        assert read(folder / f'look-e{best["epoch"]:04d}.json') == best
        with np.load(prediction_path, allow_pickle=False) as values:
            reference = {name: values[name].copy() for name in
                         ("logits", "scores", "predictions", "raw_ids", "targets", "source_labels")}
        _validate_arrays(reference, canonical_ids, canonical_targets, canonical_labels)
        runs.append({"config": cfg, "inputs": inputs, "result_path": result_path,
                     "checkpoint_path": checkpoint_path, "prediction_path": prediction_path,
                     "result_sha256": job["result_sha256"], "checkpoint_sha256": result["best"]["checkpoint_sha256"],
                     "selected_epoch": best["epoch"], "metrics": best["metrics"], "reference": reference})
    _verify_inputs(bindings)
    return gate, complete, bindings, runs, canonical_ids, canonical_targets, canonical_labels


def _snapshot_training_history(complete):
    for live_name, snapshot_name, key in (
            ("budget-ledger.json", "training-budget-ledger.json", "budget_ledger_sha256"),
            ("gpu-telemetry.jsonl", "training-gpu-telemetry.jsonl", "gpu_telemetry_sha256")):
        snapshot = OUT / snapshot_name
        if not snapshot.exists():
            assert sha(W / live_name) == complete[key], "Original training history must be preserved before replay"
            _copy_new(W / live_name, snapshot)
        assert sha(snapshot) == complete[key]
    original = read(OUT / "training-budget-ledger.json")
    current = read(W / "budget-ledger.json")
    assert current["sessions"][:len(original["sessions"])] == original["sessions"]
    assert current["cap_s"] == original["cap_s"] == 43200
    assert current["spent_s"] >= original["spent_s"]
    # Streaming prefix comparison avoids retaining a long device trace twice.
    with (OUT / "training-gpu-telemetry.jsonl").open("rb") as old, (W / "gpu-telemetry.jsonl").open("rb") as live:
        for block in iter(lambda: old.read(8 * 1024 * 1024), b""):
            assert live.read(len(block)) == block


def _save_npz(path, arrays):
    temporary = path.with_name(path.name + ".partial")
    assert not path.exists() and not temporary.exists()
    with temporary.open("xb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def replay(attempt_name):
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", attempt_name)
    assert not (OUT / "complete.json").exists(), "Completed healthy replay must not be overwritten"
    gate, training_complete, bindings, runs, ids, targets, labels = _preflight()
    OUT.mkdir(parents=True, exist_ok=True)
    publication_lock = OUT / "producer.lock"
    fd = os.open(publication_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps({"pid": os.getpid(), "time": time.time()}).encode("utf-8"))
    os.close(fd)
    attempt = OUT / attempt_name
    created = False
    active_run = None
    try:
        assert not (OUT / "complete.json").exists()
        assert not list(OUT.glob("*/complete.json")), "Preserve a completed attempt even if top-level publication was interrupted"
        attempt.mkdir(exist_ok=False)
        created = True
        _snapshot_training_history(training_complete)
        _copy_new(W / "budget-ledger.json", attempt / "budget-before.json")
        _save_new(attempt / "inputs.json", {"protected_input_sha256": bindings,
                  "gate_sha256": sha(W / "replay-go.json"), "attempt": attempt_name})
        receipts = []
        with session("selected-checkpoint-replay") as deadline:
            _verify_inputs(bindings)
            data = data_for(19994)
            assert np.array_equal(data.fold_ids["tune"], ids)
            assert np.array_equal(data.y_by_fold["tune"], targets)
            assert np.array_equal(data.class_by_fold["tune"], labels)
            for item in runs:
                cfg = item["config"]
                active_run = cfg["name"]
                assert time.monotonic() < deadline
                checkpoint = exp.torch.load(item["checkpoint_path"], map_location="cpu", weights_only=False)
                assert checkpoint["config"] == cfg and checkpoint["inputs"] == item["inputs"]
                assert checkpoint["weight_kind"] == "raw" and checkpoint["epoch"] == item["selected_epoch"]
                assert checkpoint["metrics"] == item["metrics"]
                for value in checkpoint["model"].values():
                    if value.is_floating_point():
                        assert value.dtype == exp.torch.float32 and exp.torch.isfinite(value).all()
                model = make_model(cfg["architecture"], 224).cuda().to(memory_format=exp.torch.channels_last)
                model.load_state_dict(checkpoint["model"], strict=True)
                model.eval()
                chunks, target_chunks, batch_sizes = [], [], []
                with exp.torch.inference_mode(), exp.torch.autocast("cuda", enabled=False):
                    assert not exp.torch.is_autocast_enabled("cuda")
                    for begin in range(0, 5996, 64):
                        assert time.monotonic() < deadline
                        x, y = data.x(data.fold_loc["tune"][begin:begin + 64])
                        assert x.dtype == exp.torch.float32 and x.device.type == y.device.type == "cuda"
                        assert x.shape == (len(y), 3, 224, 224)
                        z = model(x)
                        # This check is before any new softmax or argmax operation.
                        assert z.device.type == "cuda" and z.dtype == exp.torch.float32
                        assert z.shape == (len(y), 2) and exp.torch.isfinite(z).all()
                        chunks.append(z.cpu().numpy())
                        target_chunks.append(y.cpu().numpy())
                        batch_sizes.append(len(y))
                assert batch_sizes == [64] * 93 + [44] and sum(batch_sizes) == 5996
                logits = np.concatenate(chunks)
                actual = {"logits": logits, "scores": exp.torch.from_numpy(logits).softmax(1)[:, 1].numpy(),
                          "predictions": logits.argmax(1), "raw_ids": ids.copy(),
                          "targets": np.concatenate(target_chunks), "source_labels": labels.copy()}
                _validate_arrays(actual, ids, targets, labels)
                differences = _compare(actual, item["reference"])
                run_folder = attempt / cfg["name"]
                run_folder.mkdir(exist_ok=False)
                prediction_path = run_folder / "replayed.npz"
                _save_npz(prediction_path, actual)
                receipt = {"config": cfg, "selected_epoch": item["selected_epoch"],
                           "selected_result_sha256": item["result_sha256"],
                           "selected_checkpoint_sha256": item["checkpoint_sha256"],
                           "original_prediction_sha256": bindings[item["prediction_path"].relative_to(ROOT).as_posix()],
                           "fresh_prediction_sha256": sha(prediction_path), "replay_sha256": sha(__file__),
                           "rows": 5996, "batches": len(chunks), "weight_kind": "raw",
                           "raw_logit_proof": {"all_finite": True, "dtype": "float32", "device": "cuda",
                               "shape": [5996, 2], "rows": 5996, "batch_size": 64, "batches": 94,
                               "actual_batch_sizes": batch_sizes,
                               "semantics": "Finite raw CUDA logits checked before softmax and raw argmax; no loss or quality metrics computed."},
                           "actual_gpu": exp.torch.cuda.get_device_name(0), **differences}
                _save_new(run_folder / "receipt.json", receipt)
                receipts.append({"config": cfg, "receipt_path": (run_folder / "receipt.json").relative_to(W).as_posix(),
                                 "receipt_sha256": sha(run_folder / "receipt.json"),
                                 "prediction_path": prediction_path.relative_to(W).as_posix(),
                                 "prediction_sha256": sha(prediction_path), "passed": differences["passed"]})
                assert differences["passed"], differences
                del checkpoint, model, x, y, z, logits, chunks, target_chunks, actual
                gc.collect()
                exp.torch.cuda.empty_cache()
            del data
            gc.collect()
            exp.torch.cuda.empty_cache()
            assert len(receipts) == 12 and all(row["passed"] is True for row in receipts)
            _verify_inputs(bindings)
        # session has now completed its full cache/source postcheck and ledger append.
        _verify_inputs(bindings)
        _snapshot_training_history(training_complete)
        _copy_new(W / "budget-ledger.json", attempt / "budget-after.json")
        _copy_new(W / "gpu-telemetry.jsonl", attempt / "gpu-telemetry-after.jsonl")
        assert sha(W / "budget-ledger.json") == sha(attempt / "budget-after.json")
        assert sha(W / "gpu-telemetry.jsonl") == sha(attempt / "gpu-telemetry-after.jsonl")
        before_budget, after_budget = read(attempt / "budget-before.json"), read(attempt / "budget-after.json")
        assert after_budget["sessions"][:-1] == before_budget["sessions"]
        assert after_budget["sessions"][-1]["mode"] == "selected-checkpoint-replay"
        assert after_budget["cap_s"] == before_budget["cap_s"] == 43200
        assert abs(after_budget["spent_s"] - before_budget["spent_s"] - after_budget["sessions"][-1]["elapsed_s"]) < 1e-6
        for row in receipts:
            assert sha(W / row["receipt_path"]) == row["receipt_sha256"]
            assert sha(W / row["prediction_path"]) == row["prediction_sha256"]
        envelope = {"complete": True, "passed": True, "attempt": attempt_name,
                    "runs": receipts, "inventory_count": 12, "rows_per_run": 5996, "batches_per_run": 94,
                    "replay_sha256": sha(__file__), "source_sha256": gate["source_sha256"],
                    "data_ready_sha256": gate["data_ready_sha256"], "replay_go_sha256": sha(W / "replay-go.json"),
                    "quality_runs_complete_sha256": gate["quality_runs_complete_sha256"],
                    "training_complete_sha256": gate["training_complete_sha256"],
                    "protected_input_sha256": bindings,
                    "original_training_budget_snapshot_sha256": sha(OUT / "training-budget-ledger.json"),
                    "original_training_trace_snapshot_sha256": sha(OUT / "training-gpu-telemetry.jsonl"),
                    "post_replay_budget_snapshot": (attempt / "budget-after.json").relative_to(W).as_posix(),
                    "post_replay_trace_snapshot": (attempt / "gpu-telemetry-after.jsonl").relative_to(W).as_posix(),
                    "post_replay_budget_sha256": sha(attempt / "budget-after.json"),
                    "post_replay_trace_sha256": sha(attempt / "gpu-telemetry-after.jsonl"),
                    "scope": "Only previously observed tuning rows replayed; no training, thresholds, new selection, quality metrics, test or confirmation scoring."}
        _save_new(attempt / "complete.json", envelope)
        _save_new(OUT / "complete.json", envelope)
        return envelope
    except BaseException as error:
        if created:
            failure = {"passed": False, "attempt": attempt_name, "active_run": active_run,
                       "error_type": type(error).__name__, "message": str(error),
                       "traceback": traceback.format_exc(), "time": time.time(),
                       "replay_sha256": sha(__file__), "completed_envelope_published": False}
            _save_new(attempt / "failure.json", failure)
        raise
    finally:
        publication_lock.unlink()


def self_test():
    """Synthetic arrays only; this branch never reads a study score artifact."""
    ids = np.arange(4, dtype=np.int64)
    targets = np.array([0, 1, 0, 1], dtype=np.int64)
    labels = np.array([151, 281, 1, 282], dtype=np.int64)
    logits = np.array([[1., 0.], [0., 1.], [2., 0.], [0., 2.]], dtype=np.float32)
    q = np.exp(logits - logits.max(1, keepdims=True))
    good = {"logits": logits, "scores": (q / q.sum(1, keepdims=True))[:, 1],
            "predictions": logits.argmax(1), "raw_ids": ids, "targets": targets, "source_labels": labels}
    _validate_arrays(good, ids, targets, labels)
    assert _compare(good, good)["passed"] is True
    rejected = 0
    for key in ("logits", "scores"):
        for bad_value in (np.nan, np.inf, -np.inf):
            bad = {name: value.copy() for name, value in good.items()}
            bad[key].flat[0] = bad_value
            try:
                _validate_arrays(bad, ids, targets, labels)
            except AssertionError:
                rejected += 1
            else:
                raise AssertionError("Nonfinite array accepted")
    bad = {name: value.copy() for name, value in good.items()}
    bad["raw_ids"] = ids[::-1]
    try:
        _validate_arrays(bad, ids, targets, labels)
    except AssertionError:
        rejected += 1
    else:
        raise AssertionError("Wrong row order accepted")
    changed = {name: value.copy() for name, value in good.items()}
    changed["logits"][0, 0] += .001
    assert _compare(changed, good)["passed"] is False
    return {"passed": True, "synthetic_nonfinite_or_order_cases_rejected": rejected,
            "numeric_tolerance_failure_rejected": True, "no_model_or_GPU_calls": True,
            "no_actual_score_reads": True, "replay_sha256": sha(__file__)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", default="attempt-001")
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    outcome = self_test() if arguments.self_test else replay(arguments.attempt)
    print(json.dumps(outcome, indent=2, allow_nan=False))
