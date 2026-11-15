"""Measure full 5,000-photo training-only epochs on BuzzPC with discarded weights."""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ARCHITECTURES = ("cnn32", "cnn64", "cnn128", "resnet18_half", "vit128", "vit256", "convstem_vit128")


def load_historical(project):
    source = project / "work/subset-search-20261029"
    sys.path[:0] = [str(source), str(project)]
    spec = importlib.util.spec_from_file_location("historical_screen", source / "experiment.py")
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)
    return experiment


def profile(arch, experiment, data, train_ids, learning_rate):
    torch.manual_seed(42)
    model = experiment.model_for(arch, 224).to("cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4, fused=True)
    labels = data.labels.cpu().numpy()
    sampler = experiment.FullCoverageBatches(labels, 64, seed=42)
    batches = list(sampler)
    order = np.concatenate(batches)
    if len(order) != 5000 or not np.array_equal(np.sort(train_ids[order]), np.sort(train_ids)):
        raise ValueError("Benchmark must cover the full 5,000-photo training fold")
    counts = np.bincount(labels, minlength=2)
    weights = torch.tensor(5000 / (2 * counts), device="cuda", dtype=torch.float32)
    rng = torch.Generator(device="cuda").manual_seed(42)

    def update(batch):
        optimizer.zero_grad(set_to_none=True)
        x, y = data.x(batch, training=True, generator=rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = (F.cross_entropy(logits.float(), y, reduction="none") * weights[y]).mean()
        loss.backward()
        optimizer.step()
        return loss.detach()

    for batch in batches[:8]:
        update(batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = torch.stack([update(batch) for batch in batches])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if not bool(torch.isfinite(losses).all()) or any(
            not bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters() if parameter.grad is not None):
        raise ValueError("Nonfinite benchmark loss or final gradients")
    return {
        "architecture": arch,
        "warmup_batches": 8,
        "training_rows": len(order),
        "batches": len(batches),
        "tail_batch_size": len(batches[-1]),
        "training_only_seconds": seconds,
        "training_images_per_s": len(order) / seconds,
        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "batch_size": 64,
        "resolution": 224,
        "precision": "CUDA BF16 autocast, FP32 parameters and weighted cross-entropy",
        "learning_rate_profile_only": learning_rate,
        "validation_rows": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_repo", type=Path)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    experiment = load_historical(args.historical_repo.resolve())
    experiment.require_gpu()
    torch.backends.cudnn.benchmark = True
    with np.load(args.transfer / "folds.npz", allow_pickle=False) as folds:
        train_ids = folds["train_5000"]
    ids = np.load(args.transfer / "raw_ids.npy", allow_pickle=False)
    positions = np.searchsorted(ids, train_ids)
    if not np.array_equal(ids[positions], train_ids):
        raise ValueError("Training data not found")
    pixels = np.load(args.transfer / "images.npy", mmap_mode="r", allow_pickle=False)
    source_labels = np.load(args.transfer / "source_labels.npy", allow_pickle=False)[positions]
    data = experiment.Data.__new__(experiment.Data)
    data.images = torch.from_numpy(pixels[positions]).to("cuda")
    data.labels = torch.from_numpy(np.isin(source_labels, range(281, 286)).astype(np.int64)).to("cuda")
    data.mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    data.std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    results = []
    with experiment.keep_windows_awake():
        for arch in ARCHITECTURES:
            try:
                result = profile(arch, experiment, data, train_ids, 3e-4)
            except torch.cuda.OutOfMemoryError as error:
                result = {"architecture": arch, "error": str(error), "training_completed": False}
            print(json.dumps(result), flush=True)
            results.append(result)
            gc.collect()
            torch.cuda.empty_cache()
    receipt = {"torch": torch.__version__, "device": torch.cuda.get_device_name(), "quality": False,
               "outputs": "all benchmark weights discarded", "tuning_predictions": 0,
               "basis": "historical model factories; portable worker parity pending", "trials": results}
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
