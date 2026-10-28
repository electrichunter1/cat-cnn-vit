"""Bounded original-photo CUDA pipeline measurements; no quality experiment."""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch

from data.imagenet128 import CachedImages, FullCoverageBatches
from data.imagenet_fullframe_source import DEFAULT_DATA
from data.full_frame import validate_full_frame_spec
from models.execution import EXACT_GELU, execution_policy
from training.train import make_model
from training.imagenet_scale import (keep_windows_awake, make_loader, make_optimizer, train_epoch,
                                     real_amp_check, preprocess_batch)
from evaluation.interpret import vit_rollout


class RepeatedLoader:
    def __init__(self, loader, repeats):
        self.loader, self.repeats = loader, repeats
        self.dataset, self.batch_sampler = loader.dataset, loader.batch_sampler
    def __iter__(self):
        for _ in range(self.repeats):
            yield from self.loader


class GPUResidentLoader:
    def __init__(self, dataset):
        self.dataset = dataset
        self.batch_sampler = FullCoverageBatches(dataset.targets, 256, 42)
        required = len(dataset) * 3 * 128 * 128
        free, _ = torch.cuda.mem_get_info()
        if free < required + 6 * 1024**3:
            raise RuntimeError("GPU residency would leave insufficient model/activation/headroom budget")
        self.pixels = torch.empty((len(dataset), 3, 128, 128), dtype=torch.uint8, device="cuda")
        source = np.load(Path(dataset.cache) / "train-images.npy", mmap_mode="r", allow_pickle=False)
        for start in range(0, len(dataset), 256):
            stop = min(start + 256, len(dataset))
            chunk = torch.from_numpy(np.array(source[dataset.indices[start:stop]], copy=True))
            self.pixels[start:stop].copy_(chunk.to("cuda"))
        self.targets = torch.as_tensor(dataset.targets, dtype=torch.int64, device="cuda")
        torch.cuda.synchronize()
    def __iter__(self):
        for batch in self.batch_sampler:
            chosen = torch.as_tensor(batch, dtype=torch.int64, device="cuda")
            rows = torch.from_numpy(self.dataset.indices[np.asarray(batch)].copy())
            yield self.pixels.index_select(0, chosen), self.targets.index_select(0, chosen), rows


def close_loader(loader):
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
    loader.dataset.close()


def fresh_model(name):
    torch.manual_seed(42)
    model = make_model(name).cuda()
    if name == "cnn": model.to(memory_format=torch.channels_last)
    return model


def trial(name, loader, weights, optimized, steps, minimum_seconds):
    short = []
    while True:
        model = fresh_model(name)
        optimizer = make_optimizer(model, .0003, .0001)
        options = dict(precision="bf16", seed=42, channels_last=name == "cnn",
                       combine_finite_checks=optimized, cache_normalization=optimized)
        warm_start = time.perf_counter()
        train_epoch(model, RepeatedLoader(loader, 1), torch.device("cuda"), optimizer, weights,
                    epoch=0, max_batches=50, **options)
        torch.cuda.synchronize()
        warm_seconds = time.perf_counter() - warm_start
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize(); start = time.perf_counter()
        result = train_epoch(model, RepeatedLoader(loader, math.ceil((steps + 1) / 200)), torch.device("cuda"),
                             optimizer, weights, epoch=1, max_batches=steps, **options)
        torch.cuda.synchronize(); elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 1024**3
        if result["optimizer_steps"] != steps or result["images"] != steps * 256:
            raise ValueError("Actual benchmark updates/presentations differ")
        del model, optimizer
        if elapsed >= minimum_seconds:
            return {"seconds": elapsed, "images_per_second": result["images"] / elapsed,
                    "successful_updates": steps, "image_presentations": result["images"],
                    "unique_pilot_identities": result["unique_ids_visited"], "visited_order_sha256": result["visited_id_order_sha256"],
                    "warmup_batches": 50, "warmup_seconds_including_first_worker_start": warm_seconds,
                    "peak_torch_allocated_gib_including_resident_data": peak,
                    "discarded_short_measurements": short}
        short.append({"steps": steps, "seconds": elapsed})
        steps *= 2


def numerical_checks(name, dataset, weights):
    loader = make_loader(dataset, 256, 0, training=True)
    images, labels, _ = next(iter(loader))
    reference = fresh_model(name)
    amp = real_amp_check(reference, images, labels, weights, torch.device("cuda"), channels_last=name == "cnn")
    if not amp["preliminary_gate"]:
        raise ValueError("Real original-image BF16 numerical gate failed")
    final, losses = [], []
    for optimized in (False, True):
        model = copy.deepcopy(reference)
        optimizer = make_optimizer(model, .0003, .0001)
        torch.manual_seed(114)
        result = train_epoch(model, loader, torch.device("cuda"), optimizer, weights, precision="bf16", epoch=2,
                             seed=42, max_batches=1, channels_last=name == "cnn",
                             combine_finite_checks=optimized, cache_normalization=optimized)
        final.append([p.detach().cpu() for p in model.parameters()]); losses.append(result["loss"])
        del model, optimizer
    difference = max(float((a - b).abs().max()) for a, b in zip(*final, strict=True))
    if difference > 1e-6 or abs(losses[0] - losses[1]) > 1e-6:
        raise ValueError("Candidate runtime optimization changes numerical update beyond tolerance")
    forward = None
    if name == "vit":
        reference.eval()
        x = preprocess_batch(images[:8], torch.device("cuda"))
        with torch.no_grad(): native = reference(x)
        _, replay, _ = vit_rollout(reference, x, "none")
        forward = float((native - replay).abs().max())
        if forward > 2e-5: raise ValueError("Exact canonical native/rollout mismatch")
    return {"bf16": amp, "baseline_vs_optimized_one_update_max_parameter_difference": difference,
            "baseline_vs_optimized_one_update_loss_difference": abs(losses[0] - losses[1]),
            "exact_native_rollout_max_logit_error": forward, "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/fullframe_imagenet_20261028/gpu-benchmarks.json"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--minimum-seconds", type=float, default=5)
    args = parser.parse_args()
    if platform.system() != "Windows" or not torch.cuda.is_available():
        raise RuntimeError("Benchmarks must run on the assigned Windows CUDA device")
    if args.output.exists(): raise FileExistsError("Preserve existing benchmarks; choose a new output path")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    pilot = DEFAULT_DATA / "benchmark-51200"
    provenance = json.loads((pilot / "provenance.json").read_text())
    validate_full_frame_spec(provenance["preprocessing_spec"])
    dataset = CachedImages(pilot / "cache", "train", np.arange(51200))
    counts = np.bincount(dataset.targets, minlength=2)
    if counts.tolist() != [50944, 256]: raise ValueError("Pilot binary counts differ")
    weights = torch.tensor(51200 / (2 * counts), dtype=torch.float32, device="cuda")
    report = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "batch_size": 256,
              "execution_semantics": EXACT_GELU, "pilot_provenance": provenance, "results": [], "numerical_checks": {},
              "scope": "Warm50 batches; each retained timed trial >=5sec and >=400 updates, repeated3 times. Same51,200 real training-photo pilot is repeated for hardware measurements; no quality benchmark, validation/test access or long experiment. Includes preprocessing, transfer, forward/backward, finite guards, optimizer, per-image bookkeeping and final metrics."}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    with keep_windows_awake(), execution_policy(EXACT_GELU):
        for name in ("cnn", "vit"):
            report["numerical_checks"][name] = numerical_checks(name, dataset, weights)
            save()
            baseline = []
            for workers in (0, 2, 4, 8):
                loader = make_loader(dataset, 256, workers, training=True)
                trials = [trial(name, loader, weights, False, args.steps, args.minimum_seconds) for _ in range(args.trials)]
                row = {"model": name, "mode": "streamed_baseline", "workers": workers, "trials": trials,
                       "median_images_per_second": statistics.median(t["images_per_second"] for t in trials)}
                report["results"].append(row); baseline.append(row); save()
                print(json.dumps({k: row[k] for k in ("model", "mode", "workers", "median_images_per_second")}), flush=True)
                close_loader(loader)
            best_workers = max(baseline, key=lambda r: r["median_images_per_second"])["workers"]
            for mode in ("streamed_combined_finite_cached_normalization", "gpu_resident_upper_bound"):
                start = time.perf_counter()
                loader = (make_loader(dataset, 256, best_workers, training=True) if mode.startswith("streamed") else GPUResidentLoader(dataset))
                setup = time.perf_counter() - start
                trials = [trial(name, loader, weights, True, args.steps, args.minimum_seconds) for _ in range(args.trials)]
                row = {"model": name, "mode": mode, "workers": best_workers if mode.startswith("streamed") else 0,
                       "setup_seconds": setup, "trials": trials,
                       "median_images_per_second": statistics.median(t["images_per_second"] for t in trials)}
                report["results"].append(row); save()
                print(json.dumps({k: row[k] for k in ("model", "mode", "median_images_per_second")}), flush=True)
                close_loader(loader); del loader
                torch.cuda.empty_cache()
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat(); report["passed"] = True; save()


if __name__ == "__main__":
    main()
