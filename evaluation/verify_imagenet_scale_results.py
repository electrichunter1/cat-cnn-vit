"""Strict CPU-only audit of all eight ImageNet scaling runs.

Nonhistorical --runs/--data require --protocol. --allow-incomplete is progress
only: passed and complete are ALWAYS false. Final full-frame audits require a
separate --replay-receipts JSON: schema_version="prediction_replay_v1", runs=[
{model, training_images, checkpoint_sha256, predictions_sha256, protocol_sha256,
input_images_sha256, source_labels_sha256, rows, device:"cuda",
decision_rule:"raw_logit_argmax", execution_semantics, passed:true,
all_rows_in_order:true, prediction_disagreements:0, max_score_abs_error:0.0,
batch_size, raw_logit_validation:{all_finite:true,dtype:"float32",shape:"[batch,2]",
validation_point:"before loss, softmax and argmax",batches_checked}}].
Every hash must bind the actual artifacts; score tolerance is fixed at 2e-5.
Final receipt consumption requires top-level passed=true, complete=true and
exactly the eight planned identities; entries in an unfinished producer are
progress evidence only, even when all eight individual forwards have passed.
This verifier checks receipts and saved tensors; it performs no live inference.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
import subprocess

import numpy as np
import torch

from data.full_frame import validate_full_frame_spec
from data.imagenet128_source import DATASET, REVISION
from data.imagenet_fullframe_source import DATASET as FULL_DATASET, REVISION as FULL_REVISION
from models.execution import EXACT_GELU, validate_checkpoint_execution

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = Path("runs/imagenet128_scale_20261028")
DEFAULT_DATA = Path("data/external/imagenet128")
DEFAULT_PROTOCOL = Path("reports/imagenet128_scale_20261028/approved-protocol.json")
SIZES = (1000, 10000, 100000, 1000000)
MODELS = ("cnn", "vit")
CAT_CLASSES = (281, 282, 283, 284, 285)
EXPECTED_PAIRS = {(m, n) for m in MODELS for n in SIZES}
_half = np.float32(.5)
BOUNDARY_LOW = float(np.nextafter(np.nextafter(_half, np.float32(-np.inf)), np.float32(-np.inf)))
BOUNDARY_HIGH = float(np.nextafter(np.nextafter(_half, np.float32(np.inf)), np.float32(np.inf)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_predictions(target, predicted, score):
    target, predicted, score = np.asarray(target), np.asarray(predicted), np.asarray(score, dtype=float)
    require(target.ndim == predicted.ndim == score.ndim == 1 and len(target) == len(predicted) == len(score) and len(target) > 0,
            "Prediction arrays must be nonempty paired one-dimensional arrays")
    require(np.isin(target, (0, 1)).all() and np.isin(predicted, (0, 1)).all(), "Targets and predictions must be binary")
    require(np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(), "Scores must be finite probabilities in [0,1]")
    boundary = (score >= BOUNDARY_LOW) & (score <= BOUNDARY_HIGH)
    mismatch = predicted != (score > .5)
    require(not (mismatch & ~boundary).any(), "Prediction violates raw-argmax score rule outside float32 rounding boundary")
    return target.astype(np.int64), predicted.astype(np.int64), score, {
        "float32_half_boundary_rows": np.flatnonzero(boundary).tolist(),
        "rounding_ambiguous_decision_rows": np.flatnonzero(mismatch & boundary).tolist(),
        "scope": "Boundary rows require raw-logit replay; softmax alone does not resolve argmax."}


def confusion_metrics(tn, fp, fn, tp):
    require(tn + fp > 0 and tp + fn > 0, "Both target classes are required")
    a, b = 2 * tp / max(2 * tp + fp + fn, 1), 2 * tn / max(2 * tn + fp + fn, 1)
    return {"accuracy": (tp + tn) / (tp + tn + fp + fn), "balanced_accuracy": .5 * (tp / (tp + fn) + tn / (tn + fp)),
            "cat_precision": tp / max(tp + fp, 1), "cat_recall": tp / (tp + fn), "not_cat_recall": tn / (tn + fp),
            "cat_f1": a, "not_cat_f1": b, "macro_f1": .5 * (a + b), "confusion_matrix": [[tn, fp], [fn, tp]]}


def recompute(target, predicted, score):
    """Independent confusion/precision/F1 formulas and direct pairwise AUC."""
    target, predicted, score, _ = validate_predictions(target, predicted, score)
    tp = int(((target == 1) & (predicted == 1)).sum())
    tn = int(((target == 0) & (predicted == 0)).sum())
    fp = int(((target == 0) & (predicted == 1)).sum())
    fn = int(((target == 1) & (predicted == 0)).sum())
    result = confusion_metrics(tn, fp, fn, tp)
    positive, negative = score[target == 1], score[target == 0]
    wins = sum(float((negative < v).sum()) + .5 * float((negative == v).sum()) for v in positive)
    result["roc_auc"] = wins / (len(positive) * len(negative))
    return result


def compare_metrics(actual, recorded, context="metrics"):
    for key, value in actual.items():
        require(key in recorded and np.isfinite(np.asarray(recorded[key], dtype=float)).all()
                and np.allclose(value, recorded[key], rtol=0, atol=1e-12), f"Independent metric mismatch: {context}/{key}")


def validate_recorded_counts(record, images, cats, context):
    require(record.get("images") == images and record.get("cat_count") == cats and record.get("negative_count") == images - cats,
            f"Counts differ: {context}")
    c = np.asarray(record.get("confusion_matrix"))
    require(c.shape == (2, 2) and c.dtype.kind in "iu" and (c >= 0).all(), f"Invalid confusion counts: {context}")
    require(c[0].sum() == images - cats and c[1].sum() == cats, f"Confusion totals differ: {context}")
    compare_metrics(confusion_metrics(*map(int, c.ravel())), record, context)
    require(math.isfinite(record.get("roc_auc", float("nan"))) and 0 <= record["roc_auc"] <= 1, f"Invalid logged AUC: {context}")
    if "loss" in record:
        require(math.isfinite(record["loss"]) and record["loss"] >= 0, f"Invalid loss: {context}")


def load_approved_protocol(path, require_approval=True):
    p = read_json(path)
    require(not require_approval or p.get("approved_for_full_training") is True, "Final verification requires an approved protocol")
    require(type(p.get("seed")) is int and p["seed"] == 42, "Protocol must declare seed42")
    require(p.get("sizes") == list(SIZES) and p.get("models") == list(MODELS), "Protocol must declare all eight planned pairs")
    require(not require_approval or p.get("approved_train_sizes") == list(SIZES), "Protocol does not approve all four sizes")
    require(p.get("cat_classes") == list(CAT_CLASSES) and p.get("input_size") == 128, "Protocol task/input mapping differs")
    source = (p.get("dataset"), p.get("revision"))
    require(source in ((DATASET, REVISION), (FULL_DATASET, FULL_REVISION)), "Unsupported dataset/revision")
    if source == (FULL_DATASET, FULL_REVISION):
        require(p.get("input_preprocessing") == "letterbox", "Original source must declare letterbox preprocessing")
        validate_full_frame_spec(p.get("preprocessing_spec"))
        require(p.get("execution_semantics") == EXACT_GELU, "Full-frame execution policy differs")
    else:
        require(p.get("input_preprocessing") != "letterbox" and "preprocessing_spec" not in p, "Historical cropped source cannot substitute for full-frame")
    for key in ("cache_audit_sha256", "identity_audit_sha256", "indices_sha256"):
        require(is_sha256(p.get(key)), f"Missing protocol hash: {key}")
    for key in ("batch_size", "epochs", "minimum_optimizer_steps"):
        require(type(p.get(key)) is int and p[key] > 0, f"Invalid protocol {key}")
    return p, sha256(path)


def verify_cache_record(data, split, record):
    """Receipts must hash the canonical files the runner actually opens."""
    data = Path(data).resolve()
    path = (data / record["path"]).resolve()
    name = Path(record["path"]).name
    require(path == data / "cache" / name and name.startswith(split + "-") and name.endswith(".npy")
            and is_sha256(record.get("sha256")), "Cache receipt must name the canonical cache/split file")
    require(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"], f"Audited cache bytes differ: {name}")
    return name, record["sha256"]


def verify_image_array(path, count):
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    require(images.shape == (count, 3, 128, 128) and images.dtype == np.uint8, "Invalid canonical image array shape/dtype")


def verify_data(data, protocol):
    """Rehash actual cache files; verify frozen unique IDs, labels and pixel separation."""
    data, cache = Path(data).resolve(), Path(data).resolve() / "cache"
    for key, name in (("cache_audit_sha256", "cache-audit.json"), ("identity_audit_sha256", "identity-audit.json"), ("indices_sha256", "frozen-indices.npz")):
        require(sha256(cache / name) == protocol[key], f"Protocol/cache hash differs: {name}")
    audit, full = read_json(cache / "cache-audit.json"), protocol["dataset"] == FULL_DATASET
    require((audit.get("dataset"), audit.get("revision")) == (protocol["dataset"], protocol["revision"]), "Cache dataset/revision differs")
    require(not full or (audit.get("input_preprocessing") == "letterbox" and audit.get("preprocessing_spec") == protocol["preprocessing_spec"]), "Cache full-frame preprocessing differs")
    files = {}
    for split, rows in (("train", 1281167), ("validation", 50000)):
        receipt = audit["splits"][split]
        require(receipt.get("rows") == rows and receipt.get("all_images_decoded") is True, f"Incomplete source decode: {split}")
        require(not full or receipt.get("every_source_box_is_entire_oriented_photograph") is True, "Missing full-frame source-box audit")
        for record in receipt["cache_files"]:
            name, digest = verify_cache_record(data, split, record)
            require(name not in files, "Duplicate cache file receipt")
            files[name] = digest
    required = {f"{s}-{k}.npy" for s in ("train", "validation") for k in ("images", "labels", "pixel-sha256")}
    if full:
        required |= {f"{s}-{k}.npy" for s in ("train", "validation") for k in ("source-dimensions", "source-identities", "source-sha256")}
    require(required <= files.keys(), "Cache audit omits required input/identity artifacts")
    labels, hashes = {}, {}
    for split, count in (("train", 1281167), ("validation", 50000)):
        verify_image_array(cache / f"{split}-images.npy", count)
        labels[split] = np.load(cache / f"{split}-labels.npy", mmap_mode="r", allow_pickle=False)
        require(labels[split].shape == (count,) and labels[split].dtype.kind in "iu" and ((labels[split] >= 0) & (labels[split] < 1000)).all(), "Invalid source-label cache")
        pixels = np.load(cache / f"{split}-pixel-sha256.npy", mmap_mode="r", allow_pickle=False)
        require(pixels.shape == (count, 32) and pixels.dtype == np.uint8, "Invalid pixel-hash cache")
        hashes[split] = pixels
        if full:
            dimensions = np.load(cache / f"{split}-source-dimensions.npy", mmap_mode="r", allow_pickle=False)
            identities = np.load(cache / f"{split}-source-identities.npy", mmap_mode="r", allow_pickle=False)
            source_hashes = np.load(cache / f"{split}-source-sha256.npy", mmap_mode="r", allow_pickle=False)
            require(dimensions.shape == (count, 2) and dimensions.dtype.kind in "iu" and (dimensions > 0).all(), "Invalid full-frame source dimensions")
            require(identities.shape == (count,) and identities.dtype.kind in "SU" and len(np.unique(identities)) == count
                    and (identities != (b"" if identities.dtype.kind == "S" else "")).all(), "Invalid/repeated full-frame source identities")
            require(source_hashes.shape == (count, 32) and source_hashes.dtype == np.uint8, "Invalid original-source hash array")
    with np.load(cache / "frozen-indices.npz", allow_pickle=False) as archive:
        frozen = {key: archive[key].copy() for key in archive.files}
    require(set(frozen) == {"validation", "balanced_test", *(f"train_{n}" for n in SIZES)}, "Frozen membership keys differ")
    for key, ids in frozen.items():
        limit = 50000 if key == "balanced_test" else 1281167
        count = 500 if key == "balanced_test" else 2000 if key == "validation" else int(key.split("_")[1])
        require(ids.shape == (count,) and ids.dtype.kind in "iu" and len(np.unique(ids)) == count and ((ids >= 0) & (ids < limit)).all(), f"Invalid frozen membership: {key}")
    val = frozen["validation"]
    require(all((labels["train"][val] == c).sum() == 200 for c in CAT_CLASSES), "Internal validation breed counts differ")
    val_hash = np.ascontiguousarray(hashes["train"][val]).view("V32").ravel()
    test_hash = np.ascontiguousarray(hashes["validation"]).view("V32").ravel()
    require(len(np.unique(val_hash)) == 2000 and not np.intersect1d(val_hash, test_hash).size, "Internal validation duplicate/test pixel overlap")
    for n in SIZES:
        ids, counts = frozen[f"train_{n}"], protocol["counts"][str(n)]
        source = labels["train"][ids]
        require(not np.intersect1d(ids, val).size and all((source == c).sum() == n // 1000 for c in CAT_CLASSES), "Frozen disjointness/breed quota differs")
        require(counts["unique_images"] == n and counts["cat"] == n // 200 and counts["not_cat"] == n - n // 200
                and counts["by_cat_class"] == {str(c): n // 1000 for c in CAT_CLASSES}, "Protocol counts differ")
        keys = np.ascontiguousarray(hashes["train"][ids]).view("V32").ravel()
        require(len(np.unique(keys)) == n and not np.intersect1d(keys, val_hash).size and not np.intersect1d(keys, test_hash).size, f"Training uniqueness/pixel separation failed: {n}")
    for small, large in zip(SIZES, SIZES[1:]):
        require(np.isin(frozen[f"train_{small}"], frozen[f"train_{large}"]).all(), "Training sets are not nested")
    cats = np.flatnonzero(np.isin(labels["validation"], CAT_CLASSES))
    require(len(cats) == 250 and all((labels["validation"] == c).sum() == 50 for c in CAT_CLASSES)
            and np.isin(cats, frozen["balanced_test"]).all() and len(np.unique(test_hash[frozen["balanced_test"]])) == 500, "Official/balanced test membership differs")
    return {"frozen": frozen, "source_labels": labels["validation"], "cache_sha256": files,
            "receipt": {"cache_files_rehashed": len(files), "test_rows": 50000, "test_unique_pixel_hashes": len(np.unique(test_hash)), "near_duplicate_detection": False}}


def discover_runs(runs, allow_incomplete=False):
    found = {}
    for folder in sorted(Path(runs).iterdir()) if Path(runs).exists() else []:
        if not folder.is_dir() or not ((folder / "config.json").exists() or (folder / "result.json").exists()):
            continue
        config = read_json(folder / "config.json")
        pair = (config.get("model"), config.get("training_images"))
        require(type(pair[1]) is int and pair in EXPECTED_PAIRS, f"Unexpected run identity: {folder.name}")
        require(config.get("protocol", {}).get("seed") == 42, f"Wrong run seed: {folder.name}")
        require(pair not in found, f"Duplicate model/size pair: {pair}")
        found[pair] = folder
    require(allow_incomplete or set(found) == EXPECTED_PAIRS, f"Expected all eight runs; missing {sorted(EXPECTED_PAIRS - set(found))}")
    return found


def verify_history(config, result, history):
    p, n = config["protocol"], config["training_images"]
    steps = math.ceil(n / p["batch_size"])
    epochs = max(p["epochs"], math.ceil(p["minimum_optimizer_steps"] / steps))
    looks = [math.ceil(k * epochs / 10) for k in range(1, 11)]
    require(len(set(looks)) == 10 and config["epochs"] == epochs and config["selection_milestones"] == looks, "Configured epochs/ten-look schedule differs")
    require([r["epoch"] for r in history] == list(range(1, epochs + 1)), "Incomplete or unordered epoch history")
    require(config["optimizer_updates_planned"] == epochs * steps and config["unique_image_presentations_planned"] == epochs * n, "Configured exposure budget differs")
    eligible, order = [], []
    for row in history:
        epoch, train = row["epoch"], row["train"]
        require(row.get("selection_eligible") is (epoch in looks), "Validation eligibility differs")
        require(train.get("coverage_complete") is True and train.get("unique_ids_visited") == n and train.get("optimizer_steps") == steps and train.get("batches_presented") == steps, "Full unique-epoch coverage/update contract failed")
        validate_recorded_counts(train, n, n // 200, f"train epoch{epoch}")
        require(is_sha256(train.get("visited_id_order_sha256")), "Missing epoch identity-order hash")
        order.append(train["visited_id_order_sha256"])
        require(math.isfinite(row.get("peak_gpu_allocated_gib", float("nan"))) and row["peak_gpu_allocated_gib"] > 0, "Missing positive GPU allocation evidence")
        expected = epoch in looks or (epochs > 10 and epoch == 10)
        require((row.get("validation") is not None) == expected, "Unexpected/missing validation look")
        if expected:
            validate_recorded_counts(row["validation"], 2000, 1000, f"validation epoch{epoch}")
        if epoch in looks:
            eligible.append(row)
    selected = max(eligible, key=lambda r: r["validation"]["balanced_accuracy"])["epoch"]
    require(len(set(order)) == epochs, "Epoch identity-order hashes must change with each scheduled epoch")
    require(result["selected_epoch"] == selected and result.get("selection_looks") == 10, "Selected checkpoint violates validation-only/earliest-tie rule")
    require(result.get("optimizer_updates") == epochs * steps and result.get("image_presentations") == epochs * n, "Actual update/presentation totals differ")
    return {"epochs": epochs, "updates": epochs * steps, "selected_epoch": selected, "orders": order}


def validate_checkpoint(saved, config, epoch, *, optimizer_updates=None, model_factory=None):
    from training.train import make_model
    require(saved.get("training_config") == config and saved.get("epoch") == epoch and type(config.get("torch")) is str, "Checkpoint metadata/config differs")
    require(saved.get("class_to_idx") == {"not_cat": 0, "cat": 1} and saved.get("model_config") == {"name": config["model"], "image_size": 128}, "Checkpoint architecture/class mapping differs")
    validate_checkpoint_execution(saved)
    p = config["protocol"]
    if p["dataset"] == FULL_DATASET:
        require(saved.get("preprocessing") == "letterbox" and saved.get("preprocessing_spec") == p["preprocessing_spec"] and saved.get("execution_semantics") == p["execution_semantics"], "Checkpoint full-frame provenance differs")
    else:
        require(saved.get("preprocessing") != "letterbox" and "preprocessing_spec" not in saved, "Historical checkpoint preprocessing substitution")
    state = saved.get("model_state_dict", {})
    require(bool(state) and all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item() for v in state.values()), "Empty/nonfinite checkpoint state")
    model = (model_factory or make_model)(config["model"], 128)
    expected_state = model.state_dict()
    require(set(state) == set(expected_state) and all(state[key].shape == expected_state[key].shape
            and state[key].dtype == expected_state[key].dtype for key in state), "Checkpoint tensor shape/dtype differs from architecture")
    model.load_state_dict(state, strict=True)
    if optimizer_updates is not None:
        optimizer = saved.get("optimizer_state_dict", {})
        for group in optimizer.get("param_groups", []):
            for field in ("lr", "weight_decay"):
                require(field not in p or group.get(field) == p[field], f"Optimizer {field} differs from protocol")
        ids = [i for group in optimizer.get("param_groups", []) for i in group["params"]]
        parameters = list(model.parameters())
        require(len(ids) == len(set(ids)) == len(parameters) and set(ids) == set(optimizer.get("state", {})), "Optimizer state must cover every parameter")
        for i, parameter in zip(ids, parameters, strict=True):
            entry = optimizer["state"][i]
            require(set(entry) >= {"step", "exp_avg", "exp_avg_sq"}, "Missing AdamW state")
            require(all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item() for v in entry.values()), "Nonfinite optimizer state")
            require(entry["step"].numel() == 1 and entry["step"].item() == optimizer_updates, "Optimizer step counter differs")
            require(entry["exp_avg"].shape == parameter.shape and entry["exp_avg_sq"].shape == parameter.shape, "Optimizer state shape differs")
        for key, value in state.items():
            if key.endswith("num_batches_tracked"):
                require(value.item() == optimizer_updates, "CNN BatchNorm update count differs")
    return len(list(model.parameters()))


def load_checkpoint_cpu(path):
    locations = []
    def to_cpu(storage, location):
        locations.append(location)
        return storage
    return torch.load(path, map_location=to_cpu, weights_only=True), locations


@lru_cache(maxsize=None)
def source_blob_sha256(commit, name):
    return hashlib.sha256(subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{name}"], cwd=ROOT)).hexdigest()


@lru_cache(maxsize=None)
def source_tree_executables(commit):
    """Same selection as the runner, from its recorded commit rather than HEAD."""
    paths = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", commit], cwd=ROOT).decode().split("\0")
    return frozenset(path for path in paths if path and (Path(path).suffix.lower() in (".py", ".ps1", ".sh")
                     or Path(path).name.startswith("requirements") or path == ".gitattributes"))


def verify_source_receipt(config):
    require(re.fullmatch(r"[0-9a-f]{40}", config.get("code_commit", "")) is not None, "Missing source commit")
    hashes, names = config.get("code_sha256", {}), set()
    require(bool(hashes), "Missing executable source hashes")
    for path, digest in hashes.items():
        name = path.replace("\\", "/")
        if PureWindowsPath(name).is_absolute():
            marker = f"/{ROOT.name}/"
            require(marker in name, "Absolute source path is outside repository")
            name = name.split(marker, 1)[1]
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and is_sha256(digest), "Invalid source-hash entry")
        require(name not in names and source_blob_sha256(config["code_commit"], name) == digest, f"Source hash differs from recorded commit: {name}")
        names.add(name)
    require({"training/imagenet_scale.py", "data/imagenet128.py", "models/cat_CNN.py", "models/cat_ViT.py"} <= names, "Missing execution-component hashes")
    if config["protocol"]["dataset"] == FULL_DATASET:
        require(config.get("tracked_executable_source_clean") is True and {"data/full_frame.py", "models/execution.py"} <= names, "Full-frame executable source receipt incomplete/dirty")
        require(names == source_tree_executables(config["code_commit"]), "Full-frame source receipt does not cover the exact recorded executable tree")
    return len(hashes)


def verify_replay_receipt(receipt, bindings, *, execution_semantics=None):
    for key, expected in bindings.items():
        require(receipt.get(key) == expected, f"Replay receipt binding differs: {key}")
    require(receipt.get("passed") is True and receipt.get("device") == "cuda" and receipt.get("decision_rule") == "raw_logit_argmax"
            and receipt.get("all_rows_in_order") is True and type(receipt.get("prediction_disagreements")) is int and receipt["prediction_disagreements"] == 0,
            "Replay receipt must cover every raw-logit CUDA decision")
    error = receipt.get("max_score_abs_error", float("nan"))
    require(isinstance(error, (int, float)) and math.isfinite(error) and 0 <= error <= 2e-5, "Replay score error exceeds fixed tolerance")
    require("execution_semantics" in receipt and receipt["execution_semantics"] == execution_semantics, "Replay execution semantics differs")
    rows, batch = receipt.get("rows"), receipt.get("batch_size")
    require(type(rows) is int and rows > 0 and type(batch) is int and batch > 0,
            "Replay rows/batch_size must be positive integers")
    proof = receipt.get("raw_logit_validation")
    require(isinstance(proof, dict) and proof.get("all_finite") is True
            and proof.get("dtype") == "float32" and proof.get("shape") == "[batch,2]"
            and proof.get("validation_point") == "before loss, softmax and argmax"
            and type(proof.get("batches_checked")) is int and proof["batches_checked"] == (rows + batch - 1) // batch,
            "Replay requires a complete finite FP32 [batch,2] raw-logit proof before scoring")


def verify_run(folder, protocol, protocol_hash, data, replay=None, require_replay=False):
    config, result = read_json(folder / "config.json"), read_json(folder / "result.json")
    require(config.get("protocol") == protocol and config.get("protocol_sha256") == protocol_hash, "Run protocol/hash differs from supplied protocol")
    require(config.get("gpu") == "NVIDIA GeForce RTX 5070 Ti" and config.get("platform", "").startswith("Windows"), "Run does not record requested Windows NVIDIA GPU")
    n = config["training_images"]
    counts = [n - n // 200, n // 200]
    require(config.get("class_counts") == counts and np.allclose(config.get("fixed_class_weights"), n / (2 * np.asarray(counts)), atol=1e-5, rtol=1e-7), "Class counts/weights differ")
    history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
    schedule = verify_history(config, result, history)
    with (folder / "test-predictions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    identities = np.array([int(r["index"]) for r in rows])
    source = np.array([int(r["source_label"]) for r in rows])
    target, predicted, scores, boundary = validate_predictions([int(r["target"]) for r in rows], [int(r["prediction"]) for r in rows], [float(r["cat_score"]) for r in rows])
    require(np.array_equal(identities, np.arange(50000)) and np.array_equal(source, data["source_labels"]), "Official test rows/order/primary labels changed")
    require(np.array_equal(target, np.isin(source, CAT_CLASSES)), "Binary source mapping differs")
    for label, mask in (("natural_test", np.ones(50000, dtype=bool)), ("balanced_test", np.isin(identities, data["frozen"]["balanced_test"]))):
        compare_metrics(recompute(target[mask], predicted[mask], scores[mask]), result[label], f"{folder.name}/{label}")
        validate_recorded_counts(result[label], int(mask.sum()), int(target[mask].sum()), label)
    require(sha256(folder / "best.pt") == result.get("checkpoint_sha256"), "Selected checkpoint hash changed")
    best, _ = load_checkpoint_cpu(folder / "best.pt")
    validate_checkpoint(best, config, schedule["selected_epoch"])
    last, locations = load_checkpoint_cpu(folder / "last.pt")
    parameters = validate_checkpoint(last, config, schedule["epochs"], optimizer_updates=schedule["updates"])
    require(sum(s.startswith("cuda:") for s in locations) >= 3 * parameters, "Missing serialized CUDA optimizer-state evidence")
    source_files = verify_source_receipt(config)
    bindings = {"model": config["model"], "training_images": n, "checkpoint_sha256": result["checkpoint_sha256"],
                "predictions_sha256": sha256(folder / "test-predictions.csv"), "protocol_sha256": protocol_hash,
                "input_images_sha256": data["cache_sha256"]["validation-images.npy"], "source_labels_sha256": data["cache_sha256"]["validation-labels.npy"],
                "rows": 50000, "batch_size": protocol["batch_size"]}
    require(not require_replay or replay is not None, "Final full-frame verification requires separate full-test raw-logit replay receipts")
    if replay is not None:
        verify_replay_receipt(replay, bindings, execution_semantics=protocol.get("execution_semantics"))
    return {"available_checks_passed": True, "model": config["model"], "training_images": n, "updates": schedule["updates"],
            "checkpoint_sha256": result["checkpoint_sha256"], "protocol_sha256": protocol_hash,
            "image_presentations": result["image_presentations"], "selected_epoch": schedule["selected_epoch"], "orders": schedule["orders"],
            "metrics": {k: result[k] for k in ("natural_test", "balanced_test")}, "rounding_boundary": boundary,
            "checkpoint_predictions_replay_receipt_verified": replay is not None, "source_files_verified": source_files,
            "serialized_cuda_optimizer_storages": sum(s.startswith("cuda:") for s in locations)}


def validate_replay_inventory(receipt, allow_incomplete=False):
    require(receipt.get("schema_version") == "prediction_replay_v1", "Unsupported replay receipt schema")
    require(isinstance(receipt.get("runs"), list), "Replay receipt runs must be a list")
    replays = {}
    for entry in receipt["runs"]:
        require(isinstance(entry, dict), "Replay entry must be an object")
        pair = (entry.get("model"), entry.get("training_images"))
        require(type(pair[1]) is int and pair in EXPECTED_PAIRS and pair not in replays, "Unexpected/duplicate replay identity")
        replays[pair] = entry
    if not allow_incomplete:
        require(receipt.get("passed") is True and receipt.get("complete") is True,
                "Final replay producer has not completed its postflight checks")
        require(set(replays) == EXPECTED_PAIRS, "Final replay receipt must cover exactly all eight pairs")
    return replays


def verify_experiment(runs, data, protocol_path, *, allow_incomplete=False, replay_path=None, require_replay=False):
    protocol, digest = load_approved_protocol(protocol_path, require_approval=not allow_incomplete)
    found = discover_runs(runs, allow_incomplete)
    evidence = verify_data(data, protocol)
    replays = {}
    if replay_path is not None:
        replays = validate_replay_inventory(read_json(replay_path), allow_incomplete)
    require_replay = require_replay or protocol["dataset"] == FULL_DATASET
    verified, errors, orders = {}, {}, {}
    for pair, folder in found.items():
        if allow_incomplete and not (folder / "result.json").exists():
            errors[folder.name] = "Run has no final result yet"
            continue
        try:
            record = verify_run(folder, protocol, digest, evidence, replays.get(pair), require_replay and not allow_incomplete)
            order = record.pop("orders")
            if pair[1] in orders:
                require(orders[pair[1]] == order, "Architectures saw different per-epoch identity orders")
            orders[pair[1]] = order
            verified[folder.name] = record
        except (ValueError, KeyError, OSError, RuntimeError, TypeError) as error:
            errors[folder.name] = str(error)
    complete = not allow_incomplete and len(verified) == 8 and not errors
    return {"passed": complete, "complete": complete, "mode": "progress_only" if allow_incomplete else "final_artifact_verification",
            "completed_runs_verified": len(verified), "expected_runs": 8, "missing_pairs": [list(p) for p in sorted(EXPECTED_PAIRS - set(found))],
            "runs": verified, "errors": errors, "protocol_sha256": digest, "dataset": protocol["dataset"], "revision": protocol["revision"],
            "data_verification": evidence["receipt"], "replay_required_for_final": require_replay,
            "scope": "Saved-artifact audit; no live inference. Full-frame final status requires separately hash-bound raw-logit CUDA replay receipts."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--protocol", type=Path, help="Required for nonhistorical runs/data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true", help="Progress only; never final passed/complete")
    parser.add_argument("--replay-receipts", type=Path, help="prediction_replay_v1 JSON; required for final full-frame status")
    parser.add_argument("--require-replay", action="store_true", help="Also require replay receipts for historical results")
    args = parser.parse_args(argv)
    if args.protocol is None and (args.runs.resolve() != DEFAULT_RUNS.resolve() or args.data.resolve() != DEFAULT_DATA.resolve()):
        parser.error("Nonhistorical runs/data requires explicit --protocol; historical fallback is forbidden")
    output = args.output or (Path("reports/imagenet128_scale_20261028/windows-prediction-verification.json") if args.runs.resolve() == DEFAULT_RUNS.resolve() else args.runs / "result-verification.json")
    torch.set_num_threads(2)
    report = verify_experiment(args.runs, args.data, args.protocol or DEFAULT_PROTOCOL, allow_incomplete=args.allow_incomplete,
                               replay_path=args.replay_receipts, require_replay=args.require_replay)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] or args.allow_incomplete else 1


if __name__ == "__main__":
    raise SystemExit(main())
