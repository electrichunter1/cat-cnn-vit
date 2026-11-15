"""Run disjoint equalized-grid cells on MPS or CUDA with auditable full coverage.

Use benchmark mode first. Quality mode requires a frozen ownership file mapping
every new run to exactly one host, and a verified shared train/tune cache.
"""

import argparse
from contextlib import contextmanager, nullcontext
import gc
import hashlib
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from data.imagenet128 import FullCoverageBatches
from evaluation.metrics import binary_roc_auc
from models.execution import EXACT_GELU, execution_policy
from training.train import classification_metrics
from .data import SharedData, read, save, sha
from .inventory import config, grid, LOOKS, MILESTONES, learning_rate
from .models import make_model

ROOT = Path(__file__).resolve().parents[2]
REUSED = ("efficientnet_b0", "deit_tiny")


def source_hashes():
    names = ["experiments/equalized_300/" + n for n in
             ("worker.py", "data.py", "models.py", "inventory.py", "protocol.json")]
    names += ["models/cat_CNN.py", "models/cat_ViT.py", "models/execution.py",
              "data/imagenet128.py", "evaluation/metrics.py", "training/train.py"]
    return {name: sha(ROOT / name) for name in names}


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def release(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(device, generator):
    result = {"python": random.getstate(), "numpy": np.random.get_state(),
              "torch_cpu": torch.get_rng_state(), "augmentation": generator.get_state()}
    if device.type == "mps":
        result["mps"] = torch.mps.get_rng_state()
    elif device.type == "cuda":
        result["cuda"] = torch.cuda.get_rng_state_all()
    return result


def restore_rng(state, device, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    generator.set_state(state["augmentation"].cpu())
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"].cpu())
    elif device.type == "cuda":
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        raise RuntimeError(f"Unacknowledged partial checkpoint: {temporary}")
    with temporary.open("xb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def amp(device, precision):
    return torch.autocast(device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()


@contextmanager
def awake(device):
    if platform.system() == "Darwin":
        process = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        try:
            yield
        finally:
            process.terminate()
            process.wait()
    elif platform.system() == "Windows":
        from training.imagenet_scale import keep_windows_awake
        with keep_windows_awake():
            yield
    else:
        yield


@contextmanager
def host_lock(output, host):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"worker-{host}.lock"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, f"{os.getpid()} {platform.node()}".encode())
    os.close(fd)
    try:
        yield
    finally:
        path.unlink()


@torch.inference_mode()
def evaluate(model, data, output):
    model.eval()
    logits = []
    with execution_policy(EXACT_GELU):
        for start in range(0, len(data.tune_loc), 64):
            x, _ = data.batch(data.tune_loc[start:start + 64])
            z = model(x)
            if z.dtype != torch.float32 or z.shape != (len(x), 2) or not torch.isfinite(z).all():
                raise RuntimeError("Validation requires finite FP32 raw logits")
            logits.append(z.cpu().numpy())
    z = np.concatenate(logits)
    locations = data.tune_loc
    labels = np.isin(data.classes[locations], range(281, 286)).astype(np.int64)
    predictions = z.argmax(1)
    scores = torch.from_numpy(z).softmax(1)[:, 1].numpy()
    confusion = torch.bincount(torch.from_numpy(2 * labels + predictions), minlength=4).reshape(2, 2)
    metrics = classification_metrics(confusion)
    metrics["roc_auc"] = binary_roc_auc(labels.tolist(), scores.tolist())
    metrics["cross_entropy"] = float(F.cross_entropy(torch.from_numpy(z), torch.from_numpy(labels)))
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite validation predictions: {output}")
    temporary = output.with_name(output.name + ".partial.npz")
    if temporary.exists():
        raise RuntimeError(f"Unacknowledged prediction write: {temporary}")
    np.savez(temporary, logits=z, targets=labels, scores=scores, predictions=predictions,
             source_labels=data.classes[locations], raw_ids=data.tune_ids)
    temporary.replace(output)
    return metrics


def environment(device, precision):
    return {"host": platform.node(), "platform": platform.platform(), "python": sys.version,
            "torch": torch.__version__, "device": str(device), "precision": precision,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "Apple MPS",
            "augmentation_rng": "dedicated CPU generator; common new-worker stream",
            "evaluation": "canonical exact-GELU FP32; no mixed-precision evaluation"}


def train_one(cfg, data, output, host, precision, ownership_sha):
    if cfg["architecture"] in REUSED:
        raise ValueError("Reuse the verified original long300 runs; this worker handles the seven missing architectures")
    if cfg != config(cfg["architecture"], cfg["train_size"], cfg["seed"]):
        raise ValueError("Noncanonical config")
    device = data.device
    data.select(cfg["train_size"])
    binding = {"config": cfg, "sources": source_hashes(), "ownership_sha256": ownership_sha,
               "cache_receipt_sha256": sha(data.folder / "receipt.json"),
               "environment": environment(device, precision)}
    folder = output / "runs" / cfg["name"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "inputs.json").exists():
        if read(folder / "inputs.json") != binding:
            raise RuntimeError("Resume provenance/device/config changed")
    else:
        if any(folder.iterdir()):
            raise RuntimeError("Orphan run directory")
        save(folder / "inputs.json", binding)
    if (folder / "result.json").exists():
        result = read(folder / "result.json")
        if result["inputs"] != binding or result["epochs"] != 300:
            raise RuntimeError("Completed run binding differs")
        for name, digest in result["files_sha256"].items():
            if sha(folder / name) != digest:
                raise RuntimeError(f"Completed artifact changed: {name}")
        return result
    seed_all(cfg["seed"])
    model = make_model(cfg["architecture"]).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                 betas=(.9, .999), eps=1e-8, fused=device.type == "cuda")
    augmentation = torch.Generator(device="cpu").manual_seed(cfg["seed"] + 100000)
    counts = np.bincount(data.train_targets, minlength=2)
    weights = torch.tensor(cfg["train_size"] / (2 * counts), dtype=torch.float32, device=device)
    sampler = FullCoverageBatches(data.train_targets, 64, seed=cfg["seed"])
    history, looks, best, completed_epoch, elapsed, artifacts = [], [], None, 0, 0., {}
    if (folder / "last.pt").exists():
        ack = read(folder / "last-ack.json")
        if sha(folder / "last.pt") != ack["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint is ahead of its acknowledgement")
        ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if ck["inputs"] != binding:
            raise RuntimeError("Checkpoint scientific binding differs")
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        # torch.load's CPU map is deliberate; move optimizer tensors explicitly.
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and key != "step":
                    state[key] = value.to(device)
                elif isinstance(value, torch.Tensor) and device.type == "cuda":
                    state[key] = value.to(device)
        history, looks, best = ck["history"], ck["looks"], ck["best"]
        completed_epoch, elapsed, artifacts = ck["epoch"], ck["elapsed_s"], ck["artifacts"]
        for name, digest in artifacts.items():
            if sha(folder / name) != digest:
                raise RuntimeError(f"Acknowledged artifact changed: {name}")
        if [r["epoch"] for r in history] != list(range(1, completed_epoch + 1)):
            raise RuntimeError("Resume history incomplete")
        restore_rng(ck["rng"], device, augmentation)
        del ck
    elif set(p.name for p in folder.iterdir()) != {"inputs.json"}:
        raise RuntimeError("Artifacts exist before an acknowledged checkpoint")
    start = time.monotonic()
    for epoch in range(completed_epoch + 1, 301):
        if source_hashes() != binding["sources"]:
            raise RuntimeError("Frozen executable source changed during training")
        model.train()
        sampler.set_epoch(epoch - 1)
        visited, loss_sum = [], 0.
        synchronize(device)
        train_start = time.monotonic()
        for i, indices in enumerate(sampler):
            lr = learning_rate(cfg, epoch - 1, i, len(sampler))
            for group in optimizer.param_groups:
                group["lr"] = lr
            x, y = data.batch(data.train_loc[np.asarray(indices)], augmentation)
            optimizer.zero_grad(set_to_none=True)
            with amp(device, precision):
                z = model(x)
            if z.shape != (len(y), 2) or not torch.isfinite(z).all():
                raise RuntimeError("Nonfinite/malformed raw training logits")
            loss = (F.cross_entropy(z.float(), y, reduction="none") * weights[y]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            visited.extend(indices)
            loss_sum += float(loss.detach()) * len(y)
        if len(visited) != cfg["train_size"] or len(set(visited)) != cfg["train_size"]:
            raise RuntimeError("Incomplete/duplicate training coverage")
        synchronize(device)
        order = data.train_ids[np.asarray(visited)].astype("<i8")
        row = {"epoch": epoch, "coverage_rows": len(visited), "coverage_unique": len(set(visited)),
               "training_ID_order_sha256": hashlib.sha256(order.tobytes()).hexdigest(),
               "steps": len(sampler), "global_steps": epoch * len(sampler),
               "weighted_train_loss": loss_sum / len(visited), "lr": lr,
               "train_s": time.monotonic() - train_start, "tune": None}
        if epoch in LOOKS:
            prediction = folder / f"predictions-e{epoch:04d}.npz"
            metrics = evaluate(model, data, prediction)
            artifacts[prediction.name] = sha(prediction)
            row["tune"] = metrics
            look = {"epoch": epoch, "metrics": metrics, "prediction_path": prediction.name,
                    "prediction_sha256": artifacts[prediction.name]}
            looks.append(look)
            if best is None or metrics["balanced_accuracy"] > best["balanced_accuracy"]:
                atomic_torch(folder / "best.pt", {"model": model.state_dict(), "config": cfg,
                             "epoch": epoch, "metrics": metrics, "inputs": binding})
                artifacts["best.pt"] = sha(folder / "best.pt")
                best = {"epoch": epoch, "balanced_accuracy": metrics["balanced_accuracy"],
                        "checkpoint_path": "best.pt", "checkpoint_sha256": artifacts["best.pt"]}
        row["elapsed_s"] = elapsed + time.monotonic() - start
        history.append(row)
        # Keep one atomic history file, plus acknowledged resumable optimizer/RNG.
        save(folder / "history.json", history)
        artifacts["history.json"] = sha(folder / "history.json")
        if epoch in MILESTONES:
            path = folder / f"model-e{epoch:04d}.pt"
            if path.exists():
                raise RuntimeError("Unacknowledged milestone artifact")
            atomic_torch(path, {"model": model.state_dict(), "config": cfg, "epoch": epoch, "inputs": binding})
            artifacts[path.name] = sha(path)
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "rng": rng_state(device, augmentation), "inputs": binding, "epoch": epoch,
                 "history": history, "looks": looks, "best": best,
                 "elapsed_s": row["elapsed_s"], "artifacts": dict(artifacts)}
        atomic_torch(folder / "last.pt", state)
        save(folder / "last-ack.json", {"epoch": epoch, "checkpoint_sha256": sha(folder / "last.pt")})
        status = {"host": host, "device": str(device), "run": cfg["name"], "epoch": epoch,
                  "target": 300, "time": time.time(), "elapsed_s": row["elapsed_s"], "tune": row["tune"]}
        save(output / f"{host}-active-status.json", status)
        print(cfg["name"], "epoch", epoch, "seconds", round(row["elapsed_s"], 2), flush=True)
    if len(history) != 300 or [r["epoch"] for r in looks] != list(LOOKS):
        raise RuntimeError("Fixed training/evaluation budget incomplete")
    files = {**artifacts, "last.pt": sha(folder / "last.pt"), "last-ack.json": sha(folder / "last-ack.json")}
    result = {"complete": True, "inputs": binding, "config": cfg, "epochs": 300,
              "trained_epochs": 300, "image_presentations": 300 * cfg["train_size"],
              "optimizer_updates": 300 * len(sampler), "best": best, "looks": looks,
              "files_sha256": files, "parameters": sum(p.numel() for p in model.parameters()),
              "elapsed_s": elapsed + time.monotonic() - start, "scratch": True,
              "no_confirmation_or_official_test_access": True}
    save(folder / "result.json", result)
    del model, optimizer
    release(device)
    return result


def benchmark(data, architectures, precision, output):
    results = []
    data.select(19994)
    for architecture in architectures:
        seed_all(20261115)
        model = make_model(architecture).to(data.device).to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, fused=data.device.type == "cuda")
        generator = torch.Generator().manual_seed(101)
        durations = []
        for i in range(15):
            synchronize(data.device)
            start = time.monotonic()
            x, y = data.batch(data.train_loc[i * 64:(i + 1) * 64], generator)
            optimizer.zero_grad(set_to_none=True)
            with amp(data.device, precision):
                z = model(x)
            loss = F.cross_entropy(z.float(), y)
            if not torch.isfinite(loss) or not torch.isfinite(z).all():
                raise RuntimeError("Nonfinite benchmark")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            synchronize(data.device)
            if i >= 5:
                durations.append(time.monotonic() - start)
        model.eval()
        synchronize(data.device)
        start = time.monotonic()
        with torch.inference_mode(), execution_policy(EXACT_GELU):
            for i in range(5):
                x, _ = data.batch(data.train_loc[i * 64:(i + 1) * 64])
                z = model(x)
                if z.dtype != torch.float32 or not torch.isfinite(z).all():
                    raise RuntimeError("Canonical FP32 evaluation preflight failed")
        synchronize(data.device)
        row = {"architecture": architecture, "training_step_s": float(np.mean(durations)),
               "eval_batch_s": (time.monotonic() - start) / 5,
               "discarded_weights": True, "validation_access": False,
               "parameters": sum(p.numel() for p in model.parameters()), "batch": 64,
               "environment": environment(data.device, precision)}
        results.append(row)
        save(output, {"complete": len(results) == len(architectures), "trials": results, "sources": source_hashes()})
        print(row, flush=True)
        del model, optimizer, x, y, z, loss
        release(data.device)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "quality"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "work/equalized-300-20261115")
    parser.add_argument("--device", choices=("mps", "cuda"), required=True)
    parser.add_argument("--host", choices=("mac", "windows"), required=True)
    parser.add_argument("--precision", choices=("fp32", "bf16"), required=True)
    parser.add_argument("--architectures", nargs="+", default=["cnn32", "resnet18_half"])
    parser.add_argument("--ownership", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Optimized Python is unsupported")
    device = torch.device(args.device)
    if (device.type == "mps" and not torch.backends.mps.is_available()) or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Requested GPU is unavailable; CPU fallback is not allowed")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=True)
    with host_lock(args.output, args.host), awake(device), execution_policy(EXACT_GELU):
        data = SharedData(args.cache, device)
        if args.mode == "benchmark":
            benchmark(data, args.architectures, args.precision, args.output / f"benchmark-{args.host}-{args.precision}.json")
            return
        if not args.ownership:
            parser.error("Quality mode requires a frozen disjoint ownership file")
        ownership = read(args.ownership)
        if ownership.get("source_sha256") != source_hashes():
            raise RuntimeError("Ownership references different executable sources")
        expected = {c["name"] for c in grid() if c["architecture"] not in REUSED}
        if set(ownership.get("runs", {})) != expected or not set(ownership["runs"].values()) <= {"mac", "windows"}:
            raise RuntimeError("Ownership must cover all 42 missing runs exactly once")
        digest = sha(args.ownership)
        for cfg in grid():
            if ownership["runs"].get(cfg["name"]) != args.host:
                continue
            if sha(args.ownership) != digest:
                raise RuntimeError("Ownership changed during quality execution")
            train_one(cfg, data, args.output, args.host, args.precision, digest)
        save(args.output / f"{args.host}-queue-complete.json", {"complete": True, "ownership_sha256": digest,
             "runs": [k for k, v in ownership["runs"].items() if v == args.host]})


if __name__ == "__main__":
    main()
