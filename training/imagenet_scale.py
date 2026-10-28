"""Separate, protocol-gated eight-run ImageNet scaling experiment.

Use ``python -m training.imagenet_scale --help``. Full runs require a reviewed
protocol with approved_for_full_training=true; smoke mode never opens a test set.
"""
import argparse
import csv
import copy
from contextlib import nullcontext, contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import platform
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from data.cat_data import NORMALIZE_MEAN, NORMALIZE_STD
from data.imagenet128 import CachedImages, FullCoverageBatches, CAT_CLASSES, SIZES
from data.imagenet128_source import DEFAULT_DATA, DATASET, REVISION, sha256
from data.imagenet_fullframe_source import DATASET as FULL_DATASET, REVISION as FULL_REVISION
from evaluation.metrics import binary_roc_auc
from training.train import make_model, classification_metrics
from data.full_frame import full_frame_spec, validate_full_frame_spec
from models.execution import execution_policy, EXACT_GELU, validate_checkpoint_execution


@contextmanager
def keep_windows_awake():
    """Main-thread execution request only; no persistent power-policy edit."""
    if platform.system() != "Windows":
        raise RuntimeError("Windows execution request cannot run on another platform")
    continuous, system_required = 0x80000000, 0x00000001
    function = ctypes.windll.kernel32.SetThreadExecutionState
    function.argtypes, function.restype = [ctypes.c_uint], ctypes.c_uint
    previous = function(continuous | system_required)
    if not previous:
        raise OSError("Windows keep-awake request failed")
    try:
        yield
    finally:
        function(previous | continuous)


def assert_cuda_execution(model, images, targets, optimizer=None):
    if images.device.type != "cuda" or targets.device.type != "cuda":
        raise RuntimeError("Model inputs and targets must execute on Windows CUDA")
    if any(value.device.type != "cuda" for value in list(model.parameters()) + list(model.buffers())):
        raise RuntimeError("Model parameters and buffers must remain on CUDA")
    if optimizer is not None:
        for state in optimizer.state.values():
            if any(isinstance(value, torch.Tensor) and value.device.type != "cuda" for value in state.values()):
                raise RuntimeError("Optimizer tensor state must remain on CUDA")


def make_optimizer(model, lr, weight_decay):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True, capturable=True)


class GPUMonitor:
    """Low-frequency device utilization/VRAM samples, including pipeline waits."""
    def __init__(self, output):
        self.output, self.stop = output, threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while not self.stop.is_set():
            try:
                measured = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                          timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                values = [int(value.strip()) for value in measured.stdout.splitlines()[0].split(",")]
                sample = {"utc": datetime.now(timezone.utc).isoformat(), "gpu_utilization_percent": values[0],
                          "used_vram_mib": values[1], "total_vram_mib": values[2]}
                self.samples.append(sample)
                with (self.output / "gpu-telemetry.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(sample) + "\n")
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass
            self.stop.wait(2)

    def close(self):
        self.stop.set(); self.thread.join(timeout=4)
        return {"samples": len(self.samples),
                "mean_gpu_utilization_percent": float(np.mean([x["gpu_utilization_percent"] for x in self.samples])) if self.samples else None,
                "maximum_vram_mib": max((x["used_vram_mib"] for x in self.samples), default=None),
                "scope": "Device-wide samples include other applications and pipeline/validation/saving waits"}


def weighted_example_loss(logits, targets, weights):
    """Global fixed weights; mean per example, never batch-weight renormalized."""
    values = F.cross_entropy(logits.float(), targets, reduction="none")
    return (values * weights[targets]).mean()


def normalization_tensors(device):
    return (torch.tensor(NORMALIZE_MEAN, dtype=torch.float32, device=device)[None, :, None, None],
            torch.tensor(NORMALIZE_STD, dtype=torch.float32, device=device)[None, :, None, None])


def preprocess_batch(images, device, *, training=False, generator=None, order=(0, 1, 2), channels_last=False,
                     normalization=None):
    if images.dtype != torch.uint8 or images.ndim != 4 or tuple(images.shape[1:]) != (3, 128, 128):
        raise ValueError("Expected uint8 NCHW released 128px RGB images")
    x = images.to(device, non_blocking=True).float().div_(255)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    if training:
        random = torch.rand((len(x), 4), device=device, generator=generator)
        x = torch.where((random[:, 0] < 0.5)[:, None, None, None], x.flip(-1), x)
        factors = (0.9 + 0.2 * random[:, 1:])[:, :, None, None, None]
        gray_weights = x.new_tensor([0.2989, 0.587, 0.114])[None, :, None, None]
        for operation in order:
            factor = factors[:, operation]
            if operation == 0:
                x = (x * factor).clamp_(0, 1)
            else:
                gray = (x * gray_weights).sum(1, keepdim=True)
                other = gray.mean((-2, -1), keepdim=True) if operation == 1 else gray
                x = (factor * x + (1 - factor) * other).clamp_(0, 1)
    mean, std = normalization if normalization is not None else normalization_tensors(device)
    return (x - mean) / std


def probability_metrics(targets, scores, predictions=None):
    targets, scores = np.asarray(targets), np.asarray(scores)
    predictions = (scores > 0.5).astype(np.int64) if predictions is None else np.asarray(predictions)
    confusion = torch.tensor(np.bincount(2 * targets + predictions, minlength=4).reshape(2, 2))
    result = classification_metrics(confusion)
    result["roc_auc"] = binary_roc_auc(targets, scores)
    result["images"] = len(targets)
    result["cat_count"] = int(targets.sum())
    result["negative_count"] = len(targets) - int(targets.sum())
    return result


def evaluate(model, loader, device, channels_last=False):
    model.eval()
    identities, targets, scores, predicted = [], [], [], []
    numerator = torch.zeros((), device=device)
    with torch.inference_mode():
        for images, labels, rows in loader:
            x = preprocess_batch(images, device, channels_last=channels_last)
            y = labels.to(device, non_blocking=True)
            assert_cuda_execution(model, x, y)
            logits = model(x).float()
            numerator += F.cross_entropy(logits, y, reduction="sum")
            identities.append(rows.numpy())
            targets.append(y)
            scores.append(logits.softmax(1)[:, 1])
            predicted.append(logits.argmax(1))
    targets = torch.cat(targets).cpu().numpy()
    scores = torch.cat(scores).cpu().numpy()
    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite evaluation scores")
    predictions = torch.cat(predicted).cpu().numpy()
    result = probability_metrics(targets, scores, predictions)
    result["loss"] = float(numerator) / len(targets)
    return result, {"row": np.concatenate(identities), "target": targets, "prediction": predictions, "cat_score": scores}


def train_epoch(model, loader, device, optimizer, weights, *, precision, epoch, seed, clip=1.0, max_batches=None, channels_last=False,
                combine_finite_checks=False, cache_normalization=False):
    model.train()
    loader.batch_sampler.set_epoch(epoch)
    random = torch.Generator(device=device).manual_seed(seed + 100000 + epoch)
    order_rng = np.random.default_rng(seed + 200000 + epoch)
    numerator = torch.zeros((), device=device)
    targets, scores, identities, predicted = [], [], [], []
    total, actual_updates = 0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16", init_scale=1024)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    if combine_finite_checks and precision == "fp16":
        raise ValueError("Combined finite-check benchmark supports BF16/FP32 only")
    normalization = normalization_tensors(device) if cache_normalization else None
    for step, (images, labels, rows) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x = preprocess_batch(images, device, training=True, generator=random,
                             order=tuple(order_rng.permutation(3)), channels_last=channels_last,
                             normalization=normalization)
        y = labels.to(device, non_blocking=True)
        assert_cuda_execution(model, x, y, optimizer)
        optimizer.zero_grad(set_to_none=True)
        context = torch.autocast("cuda", dtype=dtype) if dtype is not None else nullcontext()
        with context:
            logits = model(x)
        loss = weighted_example_loss(logits, y, weights)
        if not combine_finite_checks and not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite training loss")
        scaler.scale(loss).backward()
        if any(parameter.grad is None or parameter.grad.device.type != "cuda" for parameter in model.parameters() if parameter.requires_grad):
            raise RuntimeError("Trainable gradients must be present on CUDA")
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(model.parameters(), clip)
        if combine_finite_checks and not bool(torch.isfinite(torch.stack((loss.detach().float(), norm.detach().float()))).all()):
            raise RuntimeError("Non-finite loss or unscaled gradients; optimizer update blocked")
        if not combine_finite_checks and not bool(torch.isfinite(norm)) and precision != "fp16":
            raise RuntimeError("Non-finite unscaled gradients")
        scale_before = scaler.get_scale()
        scaler.step(optimizer); scaler.update()
        if step == 0:
            assert_cuda_execution(model, x, y, optimizer)
        actual_updates += int(scaler.get_scale() >= scale_before)
        numerator += loss.detach() * len(y)
        targets.append(y.detach()); scores.append(logits.detach().float().softmax(1)[:, 1])
        predicted.append(logits.detach().argmax(1))
        identities.append(rows.numpy()); total += len(y)
    visited = np.concatenate(identities)
    if max_batches is None:
        expected = loader.dataset.indices
        if len(visited) != len(expected) or not np.array_equal(np.sort(visited), np.sort(expected)):
            raise RuntimeError("Every selected identity must be visited exactly once in a full epoch")
    result = probability_metrics(torch.cat(targets).cpu().numpy(), torch.cat(scores).cpu().numpy(), torch.cat(predicted).cpu().numpy())
    result.update(loss=float(numerator) / total, optimizer_steps=actual_updates,
                  batches_presented=len(identities),
                  unique_ids_visited=len(np.unique(visited)),
                  visited_id_order_sha256=hashlib.sha256(visited.astype("<i8").tobytes()).hexdigest(),
                  coverage_complete=max_batches is None)
    return result


def make_loader(dataset, batch, workers, seed=42, training=False):
    options = {"num_workers": workers, "pin_memory": True, "persistent_workers": workers > 0}
    if workers:
        options["prefetch_factor"] = 2
    if training:
        return DataLoader(dataset, batch_sampler=FullCoverageBatches(dataset.targets, batch, seed), **options)
    return DataLoader(dataset, batch_size=batch, shuffle=False, **options)


def real_amp_check(model, images, targets, weights, device, channels_last=False):
    """Fixed real batch, eval-mode gradients: isolate precision from dropout."""
    values = {}
    x = preprocess_batch(images, device, channels_last=channels_last)
    y = targets.to(device)
    for precision in ("fp32", "bf16"):
        current = copy.deepcopy(model).eval()
        with (torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()):
            logits = current(x)
        loss = weighted_example_loss(logits, y, weights)
        loss.backward()
        gradients = torch.cat([parameter.grad.flatten() for parameter in current.parameters() if parameter.grad is not None]).float()
        values[precision] = (loss.detach().float(), gradients.detach())
        del current
    relative = float((values["fp32"][0] - values["bf16"][0]).abs() / values["fp32"][0].abs())
    cosine = float(F.cosine_similarity(values["fp32"][1], values["bf16"][1], dim=0))
    finite = all(bool(torch.isfinite(value).all()) for pair in values.values() for value in pair)
    return {"finite_loss_and_gradients": finite, "relative_loss_difference": relative,
            "gradient_cosine": cosine, "preliminary_gate": finite and relative < .02 and cosine > .99,
            "scope": "One fixed real training batch, eval-mode gradients; no convergence claim"}


def load_protocol(path, data, require_approval):
    protocol = json.loads(Path(path).read_text())
    source = (protocol.get("dataset", DATASET), protocol.get("revision"))
    if source not in ((DATASET, REVISION), (FULL_DATASET, FULL_REVISION)) or protocol.get("cat_classes") != list(CAT_CLASSES):
        raise ValueError("Protocol source or class mapping differs")
    full_frame = source == (FULL_DATASET, FULL_REVISION)
    if full_frame != (protocol.get("input_preprocessing") == "letterbox"):
        raise ValueError("Full-frame training requires original-source letterbox data; a cropped mirror cannot be relabeled full-frame")
    if require_approval and protocol.get("approved_for_full_training") is not True:
        raise ValueError("Full training awaits root review and explicit protocol confirmation")
    for field, filename in (("cache_audit_sha256", "cache-audit.json"), ("identity_audit_sha256", "identity-audit.json"), ("indices_sha256", "frozen-indices.npz")):
        if sha256(data / "cache" / filename) != protocol[field]:
            raise ValueError(f"Protocol provenance changed: {filename}")
    audit = json.loads((data / "cache/cache-audit.json").read_text())
    if full_frame:
        validate_full_frame_spec(protocol.get("preprocessing_spec"))
        if protocol.get("execution_semantics") != EXACT_GELU:
            raise ValueError("Full-frame protocol must declare canonical exact-GELU execution")
        if audit.get("preprocessing_spec") != protocol["preprocessing_spec"]:
            raise ValueError("Full-frame protocol/cache preprocessing specs differ")
    if full_frame and (audit.get("dataset") != FULL_DATASET or audit.get("revision") != FULL_REVISION
                       or audit.get("input_preprocessing") != "letterbox"
                       or not all(s.get("every_source_box_is_entire_oriented_photograph") for s in audit["splits"].values())):
        raise ValueError("Full-frame source/pixel audit is missing or inconsistent")
    for split in audit["splits"].values():
        for record in split["cache_files"]:
            cached = data / record["path"]
            if cached.stat().st_size != record["bytes"] or cached.stat().st_mtime_ns != record["mtime_ns"]:
                raise ValueError("A hashed cache file changed; perform a fresh full audit")
    return protocol


def schedule(images, batch, epochs=10, minimum_steps=500):
    steps = math.ceil(images / batch)
    count = max(epochs, math.ceil(minimum_steps / steps))
    return count, sorted({math.ceil(k * count / 10) for k in range(1, 11)})


def checkpoint(model, name, epoch, config, optimizer=None):
    # Metadata is JSON, so persist plain builtin values. In particular,
    # torch.__version__ is a TorchVersion str subclass that weights_only=True
    # deliberately refuses to unpickle if stored directly inside a checkpoint.
    metadata = json.loads(json.dumps(config))
    result = {"model_config": {"name": name, "image_size": 128},
              "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
              "epoch": epoch, "class_to_idx": {"not_cat": 0, "cat": 1}, "training_config": metadata}
    if metadata.get("protocol", {}).get("input_preprocessing") == "letterbox":
        result["preprocessing"] = "letterbox"
        result["preprocessing_spec"] = metadata["protocol"]["preprocessing_spec"]
    if "execution_semantics" in metadata.get("protocol", {}):
        result["execution_semantics"] = metadata["protocol"]["execution_semantics"]
    validate_checkpoint_execution(result)
    if optimizer is not None:
        result["optimizer_state_dict"] = optimizer.state_dict()
        result["torch_rng_state"] = torch.get_rng_state()
        result["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    return result


def executable_source_receipt():
    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"]).decode().split("\0")
    selected = [p for p in tracked if p and (Path(p).suffix.lower() in (".py", ".ps1", ".sh")
                                            or Path(p).name.startswith("requirements") or p == ".gitattributes")]
    dirty = subprocess.check_output(["git", "-C", str(root), "diff", "--name-only", "HEAD", "--"]).decode().splitlines()
    dirty_source = sorted(set(dirty).intersection(selected))
    if dirty_source:
        raise RuntimeError("Freeze tracked executable source before quality training: " + ", ".join(dirty_source))
    untracked_imports = []
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(root) and path.suffix == ".py":
                relative = path.relative_to(root).as_posix()
                if relative.startswith(("data/", "models/", "training/", "evaluation/")) and relative not in selected:
                    untracked_imports.append(relative)
    if untracked_imports:
        raise RuntimeError("Executed project helper is not tracked: " + ", ".join(sorted(set(untracked_imports))))
    return {"code_sha256": {p: sha256(root / p) for p in selected},
            "git_status_porcelain": subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"]).decode().splitlines(),
            "tracked_executable_source_clean": True,
            "scope": "All tracked Python/shell/requirements sources and .gitattributes; all imported project helpers must be tracked. Docs/result changes are recorded but do not block."}


def run_one(name, size, protocol, protocol_path, data, output):
    with execution_policy(protocol.get("execution_semantics")):
        return _run_one(name, size, protocol, protocol_path, data, output)


def _run_one(name, size, protocol, protocol_path, data, output):
    source_receipt = executable_source_receipt()
    if output.exists():
        raise ValueError("Choose a new run directory; existing runs are never overwritten")
    if protocol["precision"] not in ("bf16", "fp32"):
        raise ValueError("Full experiment supports reviewed BF16 or FP32 only")
    torch.manual_seed(protocol["seed"])
    device = torch.device("cuda")
    frozen = np.load(data / "cache/frozen-indices.npz", allow_pickle=False)
    train = CachedImages(data / "cache", "train", frozen[f"train_{size}"])
    validation = CachedImages(data / "cache", "train", frozen["validation"])
    batch, workers = protocol["batch_size"], protocol["workers"]
    loader = make_loader(train, batch, workers, protocol["seed"], training=True)
    val_loader = make_loader(validation, batch, workers)
    counts = np.bincount(train.targets, minlength=2)
    if not (counts > 0).all():
        raise ValueError("Both classes are required")
    weights = torch.tensor(len(train) / (2 * counts), dtype=torch.float32, device=device)
    model = make_model(name, 128).to(device)
    if name == "cnn":
        model = model.to(memory_format=torch.channels_last)
    optimizer = make_optimizer(model, protocol["lr"], protocol["weight_decay"])
    epochs, milestones = schedule(size, batch, protocol["epochs"], protocol["minimum_optimizer_steps"])
    config = {"protocol": protocol, "protocol_sha256": sha256(protocol_path),
              "model": name, "training_images": len(train), "class_counts": counts.tolist(),
              "fixed_class_weights": weights.cpu().tolist(), "epochs": epochs,
              "selection_milestones": milestones, "optimizer_updates_planned": epochs * len(loader),
              "unique_image_presentations_planned": epochs * len(train),
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              **source_receipt,
              "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0), "platform": platform.platform(),
              "cuda_runtime": torch.version.cuda, "optimizer_implementation": "fused capturable AdamW; all optimizer tensor state asserted CUDA",
              "created_at_utc": datetime.now(timezone.utc).isoformat()}
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    monitor = GPUMonitor(output)
    best_score, best_epoch, updates, presentations = -1.0, None, 0, 0
    experiment_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        start = time.perf_counter()
        trained = train_epoch(model, loader, device, optimizer, weights,
                              precision=protocol["precision"], epoch=epoch, seed=protocol["seed"],
                              clip=protocol["gradient_clip_norm"], channels_last=name == "cnn",
                              combine_finite_checks=protocol.get("combine_finite_checks", False),
                              cache_normalization=protocol.get("cache_normalization", False))
        torch.cuda.synchronize(); elapsed = time.perf_counter() - start
        updates += trained["optimizer_steps"]; presentations += trained["images"]
        if trained["optimizer_steps"] != len(loader):
            raise RuntimeError("Skipped optimizer update invalidates the predeclared schedule; stop for review")
        record = {"epoch": epoch, "train": trained, "train_seconds": elapsed,
                  "train_images_per_second": len(train) / elapsed,
                  "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                  "selection_eligible": epoch in milestones, "validation": None}
        if epoch in milestones or (epochs > 10 and epoch == 10):
            start = time.perf_counter()
            measured, _ = evaluate(model, val_loader, device, channels_last=name == "cnn")
            record["validation"], record["validation_seconds"] = measured, time.perf_counter() - start
            if epoch == 10 and epochs > 10:
                torch.save(checkpoint(model, name, epoch, config), output / "epoch10-diagnostic.pt")
            if epoch in milestones and measured["balanced_accuracy"] > best_score:
                best_score, best_epoch = measured["balanced_accuracy"], epoch
                torch.save(checkpoint(model, name, epoch, config), output / "best.pt")
        torch.save(checkpoint(model, name, epoch, config, optimizer), output / "last.pt")
        with (output / "history.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"{name} N={size:,} epoch {epoch}/{epochs}: {len(train)/elapsed:.0f} images/s; updates={updates}; validation={record['validation']}", flush=True)
    if updates < protocol["minimum_optimizer_steps"] or best_epoch is None:
        raise RuntimeError("Experiment update or checkpoint-selection contract failed")
    selected = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state_dict"])
    # The final test split is first opened only after validation selected weights.
    test = CachedImages(data / "cache", "validation", np.arange(50000, dtype=np.int64))
    natural, predictions = evaluate(model, make_loader(test, batch, workers), device, channels_last=name == "cnn")
    mask = np.isin(predictions["row"], frozen["balanced_test"])
    if mask.sum() != 500:
        raise RuntimeError("Frozen balanced headline does not select exactly 500 test identities")
    balanced = probability_metrics(predictions["target"][mask], predictions["cat_score"][mask], predictions["prediction"][mask])
    np.savez_compressed(output / "test-predictions.npz", **predictions)
    source_labels = np.load(data / "cache/validation-labels.npy", mmap_mode="r", allow_pickle=False)
    with (output / "test-predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "target", "prediction", "cat_score", "source_label"])
        for row, target, predicted, score in zip(predictions["row"], predictions["target"], predictions["prediction"], predictions["cat_score"]):
            writer.writerow([int(row), int(target), int(predicted), float(score), int(source_labels[row])])
    result = {"selected_epoch": best_epoch, "selection_looks": len(milestones),
              "optimizer_updates": updates, "image_presentations": presentations,
              "natural_test": natural, "balanced_test": balanced,
              "checkpoint_sha256": sha256(output / "best.pt"),
              "gpu_telemetry": monitor.close(),
              "elapsed_seconds_including_validation_saving_test": time.perf_counter() - experiment_start}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "train"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--model", choices=("cnn", "vit"), required=True)
    parser.add_argument("--size", type=int, choices=SIZES, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.protocol or args.data / "cache/proposed-protocol.json"
    protocol = load_protocol(path, args.data, require_approval=args.mode == "train")
    if platform.system() != "Windows":
        raise RuntimeError("This experiment is assigned to Windows GPU; this host is not Windows")
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires the verified Windows CUDA GPU")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    if args.mode == "train":
        if args.size not in protocol.get("approved_train_sizes", []):
            raise ValueError("This training size has not received explicit protocol approval")
        if args.output is None:
            parser.error("--output must be a new run directory")
        with keep_windows_awake():
            run_one(args.model, args.size, protocol, path, args.data, args.output)
    else:
        # A partial, discarded training microbenchmark; no validation or test reads.
        frozen = np.load(args.data / "cache/frozen-indices.npz", allow_pickle=False)
        dataset = CachedImages(args.data / "cache", "train", frozen["train_100000"])
        loader = make_loader(dataset, protocol["batch_size"], protocol["workers"], protocol["seed"], training=True)
        torch.manual_seed(protocol["seed"])
        model = make_model(args.model).cuda()
        if args.model == "cnn":
            model = model.to(memory_format=torch.channels_last)
        counts = np.bincount(dataset.targets, minlength=2)
        weights = torch.tensor(len(dataset) / (2 * counts), device="cuda", dtype=torch.float32)
        optimizer = make_optimizer(model, protocol["lr"], protocol["weight_decay"])
        images, targets, _ = next(iter(loader))
        numerical = real_amp_check(model, images, targets, weights, torch.device("cuda"), args.model == "cnn")
        if not numerical["preliminary_gate"]:
            raise RuntimeError(f"Real-data AMP check needs review: {numerical}")
        # Warm the kernels and persistent workers before the timed preview.
        train_epoch(model, loader, torch.device("cuda"), optimizer, weights,
                    precision=protocol["precision"], epoch=0, seed=protocol["seed"], max_batches=4,
                    channels_last=args.model == "cnn")
        torch.cuda.synchronize(); start = time.perf_counter()
        checked = train_epoch(model, loader, torch.device("cuda"), optimizer, weights,
                              precision=protocol["precision"], epoch=1, seed=protocol["seed"], max_batches=20,
                              channels_last=args.model == "cnn")
        torch.cuda.synchronize(); elapsed = time.perf_counter() - start
        checked.update(model=args.model, warm_pipeline_seconds=elapsed, numerical=numerical,
                       images_per_second=checked["images"] / elapsed,
                       peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                       scope="Twenty real training batches on disposable random weights; no checkpoint, validation or test")
        preview = args.data / "cache" / f"{args.model}-gpu-smoke.json"
        preview.write_text(json.dumps(checked, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(checked, indent=2))


if __name__ == "__main__":
    main()
