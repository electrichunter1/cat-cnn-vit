"""Bounded original-photo CUDA pipeline measurements; no quality experiment."""
import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import torch

from data.imagenet128 import CachedImages, FullCoverageBatches
from data.imagenet_fullframe_source import DEFAULT_DATA
from data.imagenet128_source import sha256
from data.full_frame import validate_full_frame_spec
from models.execution import EXACT_GELU, execution_policy
from training.train import make_model
from training.imagenet_scale import (keep_windows_awake, make_loader, make_optimizer, train_epoch,
                                     real_amp_check, preprocess_batch, executable_source_receipt)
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


def verify_pilot_cache(pilot, provenance):
    for name, record in provenance["cache_files"].items():
        path = pilot / "cache" / name
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError("Pilot cache differs from creation-time SHA256 receipt")
    if sha256(pilot / "source-manifest.csv") != provenance["manifest_sha256"]:
        raise ValueError("Pilot source identity manifest changed")
    return {"passed": True, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "checked_before_timing": True, "files": list(provenance["cache_files"])}


def resident_input_parity(dataset, resident):
    streamed = make_loader(dataset, 256, 0, training=True)
    streamed.batch_sampler.set_epoch(13); resident.batch_sampler.set_epoch(13)
    identities = []
    for cpu, gpu in zip(streamed, resident, strict=True):
        if not torch.equal(cpu[0].to("cuda"), gpu[0]) or not torch.equal(cpu[1].to("cuda"), gpu[1]) or not torch.equal(cpu[2], gpu[2]):
            raise ValueError("Resident and streamed pixels/labels/original cache row identities differ")
        identities.extend(cpu[2].tolist())
    if sorted(identities) != sorted(dataset.indices.tolist()):
        raise ValueError("Resident pilot coverage differs")
    import hashlib
    return {"passed": True, "images_compared_byte_for_byte": len(identities),
            "labels_and_original_row_order_equal": True,
            "original_identity_mapping": "Equal cache-row order references the same SHA256-verified source-manifest filename/label mapping",
            "visit_order_sha256": hashlib.sha256(np.array(identities, dtype="<i8").tobytes()).hexdigest()}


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


def update_snapshot(name, loader, weights, optimized):
    model = fresh_model(name)
    optimizer = make_optimizer(model, .0003, .0001)
    torch.manual_seed(114)
    result = train_epoch(model, loader, torch.device("cuda"), optimizer, weights, precision="bf16", epoch=2,
                         seed=42, max_batches=1, channels_last=name == "cnn",
                         combine_finite_checks=optimized, cache_normalization=optimized)
    snapshot = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "optimizer": {f"{index}:{key}": value.detach().cpu().clone()
                              for index, state in optimizer.state_dict()["state"].items()
                              for key, value in state.items() if isinstance(value, torch.Tensor)}, "loss": result["loss"]}
    if not math.isfinite(snapshot["loss"]) or not all(bool(torch.isfinite(value).all()) for kind in ("model", "optimizer") for value in snapshot[kind].values()):
        raise ValueError("Nonfinite numerical-parity snapshot")
    return snapshot


def state_difference(a, b, kind):
    if a[kind].keys() != b[kind].keys(): raise ValueError("Optimizer/model state keys differ")
    difference = max(float((a[kind][key].float() - b[kind][key].float()).abs().max()) for key in a[kind])
    if not math.isfinite(difference): raise ValueError("Nonfinite state difference cannot pass parity")
    return difference


def numerical_checks(name, dataset, weights, resident):
    loader = make_loader(dataset, 256, 0, training=True)
    images, labels, _ = next(iter(loader))
    reference = fresh_model(name)
    amp = real_amp_check(reference, images, labels, weights, torch.device("cuda"), channels_last=name == "cnn")
    if not amp["preliminary_gate"]:
        raise ValueError("Real original-image BF16 numerical gate failed")
    baseline = update_snapshot(name, loader, weights, False)
    optimized = update_snapshot(name, loader, weights, True)
    resident_state = update_snapshot(name, resident, weights, True)
    difference = state_difference(baseline, optimized, "model")
    optimizer_difference = state_difference(baseline, optimized, "optimizer")
    resident_difference = state_difference(optimized, resident_state, "model")
    resident_optimizer_difference = state_difference(optimized, resident_state, "optimizer")
    loss_difference = max(abs(baseline["loss"] - optimized["loss"]), abs(optimized["loss"] - resident_state["loss"]))
    if max(difference, optimizer_difference, resident_difference, resident_optimizer_difference, loss_difference) > 1e-6:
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
            "baseline_vs_optimized_one_update_optimizer_difference": optimizer_difference,
            "resident_vs_streamed_one_update_model_state_difference": resident_difference,
            "resident_vs_streamed_one_update_optimizer_difference": resident_optimizer_difference,
            "maximum_one_update_loss_difference": loss_difference,
            "exact_native_rollout_max_logit_error": forward, "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/fullframe_imagenet_20261028/gpu-benchmarks.json"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--minimum-seconds", type=float, default=5)
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4, 8])
    args = parser.parse_args()
    if args.trials < 3 or args.steps < 200 or args.minimum_seconds < 5 or any(w < 0 for w in args.workers):
        parser.error("Require >=3 trials, >=200 timed steps, >=5 seconds and nonnegative workers")
    if platform.system() != "Windows" or not torch.cuda.is_available():
        raise RuntimeError("Benchmarks must run on the assigned Windows CUDA device")
    if args.output.exists(): raise FileExistsError("Preserve existing benchmarks; choose a new output path")
    source_receipt = executable_source_receipt()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    pilot = DEFAULT_DATA / "benchmark-51200"
    provenance = json.loads((pilot / "provenance.json").read_text())
    validate_full_frame_spec(provenance["preprocessing_spec"])
    cache_verification = verify_pilot_cache(pilot, provenance)
    dataset = CachedImages(pilot / "cache", "train", np.arange(51200))
    counts = np.bincount(dataset.targets, minlength=2)
    if counts.tolist() != [50944, 256]: raise ValueError("Pilot binary counts differ")
    weights = torch.tensor(51200 / (2 * counts), dtype=torch.float32, device="cuda")
    report = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
              "cli_arguments": sys.argv[1:],
              "requested_trial_count": args.trials, "requested_timed_steps": args.steps,
              "minimum_retained_seconds": args.minimum_seconds, "executable_source_receipt": source_receipt,
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "batch_size": 256,
              "execution_semantics": EXACT_GELU, "pilot_provenance": provenance, "results": [], "numerical_checks": {},
              "cache_sha256_verified_before_timing": cache_verification, "gpu_resident_input_parity": None,
              "configured_workers": args.workers,
              "scope": f"Warm50 batches; retained timed trials >={args.minimum_seconds}sec and >={args.steps} updates, repeated{args.trials} times. Same51,200 official training-photo pilot repeated for hardware measurements; no official validation/test split, quality scoring/checkpoint selection or long experiment. The separate training-derived internal validation reserve was not excluded from this hardware-only pilot; pilot models are discarded. Includes preprocessing, transfer, forward/backward, finite guards, optimizer, per-image bookkeeping and final metrics. Steady-state timing excludes setup/preload, which is reported separately."}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    with keep_windows_awake(), execution_policy(EXACT_GELU):
        resident = GPUResidentLoader(dataset)
        report["gpu_resident_input_parity"] = resident_input_parity(dataset, resident)
        for name in ("cnn", "vit"):
            report["numerical_checks"][name] = numerical_checks(name, dataset, weights, resident)
            save()
        del resident
        torch.cuda.empty_cache()
        for name in ("cnn", "vit"):
            baseline = []
            for workers in args.workers:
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
