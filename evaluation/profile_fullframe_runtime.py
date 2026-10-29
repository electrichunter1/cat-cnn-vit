"""Profile frozen million-photo TRAIN IDs on Windows CUDA; discard every model.

Three complete epochs per model/worker setting measure random-access cache I/O,
not a tiny repeatedly cached prefix. No validation/test model scoring occurs.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
import torch

from data.imagenet128 import CachedImages
from data.imagenet_fullframe_source import DEFAULT_DATA, DATASET
from evaluation.benchmark_fullframe_gpu import close_loader, fresh_model, update_snapshot, state_difference
from evaluation.verify_imagenet_scale_results import load_approved_protocol, verify_data, sha256
from models.execution import EXACT_GELU, execution_policy
from training.imagenet_scale import (executable_source_receipt, keep_windows_awake, load_protocol,
                                     make_loader, make_optimizer, real_amp_check, train_epoch)


def now():
    return datetime.now(timezone.utc).isoformat()


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def options(name):
    return dict(precision="bf16", seed=42, channels_last=name == "cnn",
                combine_finite_checks=True, cache_normalization=True)


def numerical_check(name, loader, weights):
    images, targets, _ = next(iter(loader))
    model = fresh_model(name)
    check = real_amp_check(model, images, targets, weights, torch.device("cuda"), channels_last=name == "cnn")
    del model
    if not check["preliminary_gate"]:
        raise RuntimeError("Actual frozen-train BF16 numerical check failed")
    reference = update_snapshot(name, loader, weights, False)
    candidate = update_snapshot(name, loader, weights, True)
    differences = {kind: state_difference(reference, candidate, kind) for kind in ("model", "optimizer")}
    differences["loss"] = abs(reference["loss"] - candidate["loss"])
    if not all(np.isfinite(v) and v <= 1e-6 for v in differences.values()):
        raise RuntimeError("Actual-corpus optimized update differs")
    return {"bf16": check, "one_update_differences": differences, "passed": True}


def profile_trace(name, loader, weights, path):
    if path.exists():
        raise FileExistsError("Preserve existing profiler traces")
    model, optimizer = fresh_model(name), None
    try:
        optimizer = make_optimizer(model, .0003, .0001)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, record_shapes=True) as trace:
            train_epoch(model, loader, torch.device("cuda"), optimizer, weights,
                        epoch=19, max_batches=20, **options(name))
            torch.cuda.synchronize()
        trace.export_chrome_trace(str(path))
        rows = [{"operation": e.key, "calls": e.count,
                 "self_cpu_us": e.self_cpu_time_total,
                 "self_device_us": e.self_device_time_total} for e in trace.key_averages()]
        return {"trace_path": str(path.resolve()), "trace_sha256": sha256(path),
                "profiled_updates": 20, "timing_used_for_worker_selection": False,
                "cuda_kernel_events_available": sum(r["self_device_us"] for r in rows) > 0,
                "scope": "Profiler overhead excluded from throughput trials. If CUDA events are unavailable in this Windows build, CPU trace and separate NVIDIA telemetry are retained without claiming a kernel trace.",
                "largest_cpu_operations": sorted(rows, key=lambda r: r["self_cpu_us"], reverse=True)[:20],
                "largest_device_operations": sorted(rows, key=lambda r: r["self_device_us"], reverse=True)[:20]}
    finally:
        del model, optimizer


def verify_telemetry(path, gpu_name, *, expected_start=None, expected_end=None, restrict_to_window=False):
    samples, dropped = [], 0
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, skipinitialspace=True):
            try:
                stamp = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").astimezone().isoformat()
                utilization = float(row["utilization.gpu [%]"].split()[0])
                memory = float(row["memory.used [MiB]"].split()[0])
                if (row["name"].strip() != gpu_name or not 0 <= utilization <= 100
                        or not math.isfinite(memory) or not memory > 0):
                    raise ValueError("Invalid selected-GPU sample")
                samples.append({"timestamp": stamp, "gpu_percent": utilization, "memory_mib": memory})
            except (KeyError, TypeError, ValueError, AttributeError):
                dropped += 1
    if restrict_to_window:
        if expected_start is None or expected_end is None:
            raise ValueError("Per-trial telemetry requires explicit window bounds")
        window_start, window_end = datetime.fromisoformat(expected_start), datetime.fromisoformat(expected_end)
        samples = [s for s in samples if window_start <= datetime.fromisoformat(s["timestamp"]) <= window_end]
    if len(samples) < 2 or dropped > max(1, len(samples) // 5) or not max(s["gpu_percent"] for s in samples) > 0:
        raise RuntimeError("NVIDIA telemetry does not contain sustained valid samples from the selected GPU")
    stamps = [datetime.fromisoformat(s["timestamp"]) for s in samples]
    gaps = [(b - a).total_seconds() for a, b in zip(stamps, stamps[1:])]
    warnings = []
    if not all(gap > 0 for gap in gaps):
        warnings.append("Sample timestamps are not strictly increasing")
    if max(gaps) > 5:
        warnings.append("Telemetry has a sampling gap longer than five seconds")
    if expected_start is None or expected_end is None:
        warnings.append("Measurement window bounds were not supplied")
    else:
        start, end = datetime.fromisoformat(expected_start), datetime.fromisoformat(expected_end)
        duration = (end - start).total_seconds()
        span = (stamps[-1] - stamps[0]).total_seconds()
        if (duration <= 0 or abs((stamps[0] - start).total_seconds()) > 5
                or abs((end - stamps[-1]).total_seconds()) > 5 or span < .9 * duration):
            warnings.append("Samples do not cover the measurement window")
    return {"path": str(path.resolve()), "sha256": sha256(path), "valid_samples": len(samples),
            "dropped_malformed_samples": dropped, "first_sample": samples[0], "last_sample": samples[-1],
            "sample_scope": "Actual synchronized trial interval" if restrict_to_window else "Entire monitoring interval, including numerical checks, all trials and optional profiling",
            "malformed_sample_count_scope": "Whole CSV; incomplete final record may be outside this trial",
            "expected_start": expected_start, "expected_end": expected_end,
            "sample_span_seconds": (stamps[-1] - stamps[0]).total_seconds(),
            "largest_sample_gap_seconds": max(gaps), "coverage_complete": not warnings,
            "coverage_warnings": warnings,
            "max_gpu_percent": max(s["gpu_percent"] for s in samples),
            "median_gpu_percent": statistics.median(s["gpu_percent"] for s in samples),
            "fraction_nonzero_gpu_samples": sum(s["gpu_percent"] > 0 for s in samples) / len(samples),
            "peak_memory_mib": max(s["memory_mib"] for s in samples)}


def full_trial(name, loader, weights, trial_number):
    model = fresh_model(name)
    optimizer = make_optimizer(model, .0003, .0001)
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started_at_utc = now()
        start = time.perf_counter()
        result = train_epoch(model, loader, torch.device("cuda"), optimizer, weights,
                             epoch=trial_number, **options(name))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        completed_at_utc = now()
        if result["images"] != 1000000 or result["unique_ids_visited"] != 1000000 or not result["coverage_complete"]:
            raise RuntimeError("Full randomized training-cache coverage failed")
        if result["optimizer_steps"] != len(loader):
            raise RuntimeError("Successful update count differs")
        return {"trial": trial_number, "started_at_utc": started_at_utc, "completed_at_utc": completed_at_utc,
                "seconds": elapsed, "images_per_second": 1000000 / elapsed,
                "images": result["images"], "unique_ids": result["unique_ids_visited"],
                "optimizer_steps": result["optimizer_steps"], "coverage_complete": True,
                "visited_id_order_sha256": result["visited_id_order_sha256"],
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3}
    finally:
        del model, optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--skip-profiler", action="store_true",
                        help="Skip optional traces; throughput and NVIDIA telemetry are still measured")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous measurements; choose a new output path")
    if args.trials < 3 or not args.workers or len(set(args.workers)) != len(args.workers) or any(w < 0 for w in args.workers):
        parser.error("Require >=3 trials and unique nonnegative worker settings")
    if platform.system() != "Windows" or not torch.cuda.is_available():
        raise RuntimeError("This experiment requires BuzzPC Windows CUDA")
    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5070 Ti":
        raise RuntimeError("Use the assigned Windows RTX 5070 Ti")
    protocol = load_protocol(args.protocol, args.data, require_approval=False)
    load_approved_protocol(args.protocol, require_approval=False)
    if protocol["dataset"] != DATASET or protocol["batch_size"] != 256 or protocol["precision"] != "bf16":
        raise ValueError("Runtime profile requires the reviewed original-photo batch256 BF16 design")
    fixed = {"seed": 42, "lr": .0003, "weight_decay": .0001, "gradient_clip_norm": 1.0, "optimizer": "AdamW"}
    if any(protocol.get(key) != value for key, value in fixed.items()):
        raise ValueError("Runtime profile requires the reviewed seed/optimizer/lr/weight-decay/clip settings")
    receipt = executable_source_receipt()
    data_audit = verify_data(args.data, protocol)
    frozen = data_audit["frozen"]
    dataset = CachedImages(args.data / "cache", "train", frozen["train_1000000"])
    if np.intersect1d(dataset.indices, frozen["validation"]).size:
        raise RuntimeError("Runtime training IDs overlap the internal reserve")
    counts = np.bincount(dataset.targets, minlength=2)
    weights = torch.tensor(len(dataset) / (2 * counts), dtype=torch.float32, device="cuda")
    torch.set_num_threads(4)
    report = {"started_at_utc": now(), "platform": platform.system(), "host": platform.node(),
              "gpu": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
              "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
              "protocol_sha256": sha256(args.protocol), "data_audit": data_audit["receipt"],
              "source_receipt": receipt, "execution_semantics": EXACT_GELU,
              "unique_training_photos": 1000000, "internal_validation_overlap": 0,
              "frozen_train_ids_sha256": hashlib.sha256(dataset.indices.astype("<i8").tobytes()).hexdigest(),
              "scope": "Hardware measurements on frozen training IDs only; models and optimizer updates discarded; no held-out model scoring or checkpoint selection. Repeated epochs are presentations, not additional unique images.",
              "os_cache_scope": "Full-cache SHA256 verification runs before timing. OS caches are not evicted or reset. These are repeated full-working-set measurements, not cold-storage benchmarks. Each trial uses a different seeded epoch order, shared across settings and models.",
              "optimized_options": {"combine_finite_checks": True, "cache_normalization": True},
              "actual_fixed_settings": fixed,
              "runtime_candidate_overrides": "Worker settings and the two optimized runtime options are explicit candidates; they do not rewrite the supplied candidate protocol. Final launch protocol must bind the selected options.",
              "worker_plan": args.workers, "trials_per_model_worker": args.trials,
              "loader_startup": {},
              "memory_scope": "Per-trial PyTorch allocated peak includes the active model/optimizer and fixed weights. PyTorch reserved memory reflects this process's allocator history. NVIDIA device-used memory also includes CUDA context and other Windows GPU users; it is not model-exclusive VRAM.",
              "numerical_checks": {}, "results": [], "profiles": {}, "complete": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    telemetry_path = args.output.with_suffix(".gpu.csv")
    output_key = hashlib.sha256(str(args.output.resolve()).encode()).hexdigest()[:12]
    trace_folder = Path("work/fullframe-runtime-traces") / f"{args.output.stem}-{output_key}"
    trace_folder.mkdir(parents=True, exist_ok=False)
    telemetry = None
    write_report(args.output, report)
    try:
        with keep_windows_awake(), execution_policy(EXACT_GELU), telemetry_path.open("x") as log:
            report["telemetry_started_at_utc"] = now()
            telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,name,utilization.gpu,memory.used,power.draw,temperature.gpu",
                                          "--format=csv", "--loop=1"], stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
            time.sleep(.2)
            if telemetry.poll() is not None:
                raise RuntimeError("NVIDIA telemetry exited before measurements")
            loaders = {w: make_loader(dataset, 256, w, training=True) for w in args.workers}
            try:
                check_loader = make_loader(dataset, 256, 0, training=True)
                try:
                    for name in ("cnn", "vit"):
                        report["numerical_checks"][name] = numerical_check(name, check_loader, weights)
                finally:
                    close_loader(check_loader)
                # Start persistent workers once outside every timed epoch. The
                # actual timed iterator resets to the declared trial epoch and
                # train_epoch still proves complete, paired once-per-ID visits.
                for worker, loader in loaders.items():
                    loader.batch_sampler.set_epoch(0)
                    startup_at = now()
                    startup_start = time.perf_counter()
                    iterator = iter(loader)
                    first = next(iterator)
                    report["loader_startup"][str(worker)] = {
                        "started_at_utc": startup_at, "seconds": time.perf_counter() - startup_start,
                        "first_batch_images": len(first[1]), "excluded_from_trial_timing": True,
                        "scope": "Initial worker creation and first prefetched CPU batch; no model updates. OS-cache state is not reset."}
                    del first, iterator
                write_report(args.output, report)
                for trial in range(args.trials):
                    names = ("cnn", "vit") if trial % 2 == 0 else ("vit", "cnn")
                    workers = args.workers if trial % 2 == 0 else list(reversed(args.workers))
                    for name in names:
                        for worker in workers:
                            if telemetry.poll() is not None:
                                raise RuntimeError("NVIDIA telemetry stopped during measurements")
                            loader = loaders[worker]
                            row = {"model": name, "workers": worker,
                                   **full_trial(name, loader, weights, trial + 1)}
                            report["results"].append(row)
                            write_report(args.output, report)
                            print(json.dumps(row), flush=True)
                report["throughput_trials_complete"] = True
                write_report(args.output, report)
                for name in ("cnn", "vit"):
                    if args.skip_profiler:
                        report["profiles"][name] = {"skipped_explicitly": True, "cuda_kernel_events_available": False}
                    else:
                        try:
                            report["profiles"][name] = profile_trace(name, loaders[args.workers[0]], weights,
                                                                     trace_folder / f"{args.output.stem}-{name}.json")
                        except Exception as error:
                            report["profiles"][name] = {"trace_unavailable": True, "cuda_kernel_events_available": False,
                                                        "error_type": type(error).__name__, "error": str(error),
                                                        "scope": "Optional profiler failed; retained full-epoch timing trials remain available. No kernel trace is claimed."}
                    write_report(args.output, report)
                if telemetry.poll() is not None:
                    raise RuntimeError("NVIDIA telemetry stopped before measurement completion")
            finally:
                for loader in loaders.values():
                    close_loader(loader)
    finally:
        report["telemetry_ended_at_utc"] = now()
        if telemetry is not None and telemetry.poll() is None:
            telemetry.terminate()
            telemetry.wait()
    totals = {w: sum(statistics.median(r["seconds"] for r in report["results"] if r["model"] == name and r["workers"] == w)
                     for name in ("cnn", "vit")) for w in args.workers}
    best = min(totals, key=totals.get)
    for trial in range(1, args.trials + 1):
        if len({r["visited_id_order_sha256"] for r in report["results"] if r["trial"] == trial}) != 1:
            raise RuntimeError("Models/worker settings did not see the same randomized full-epoch order")
    if executable_source_receipt()["code_sha256"] != receipt["code_sha256"]:
        raise RuntimeError("Executable sources changed during runtime measurement")
    if sha256(args.protocol) != report["protocol_sha256"]:
        raise RuntimeError("Candidate protocol changed during runtime measurement")
    load_protocol(args.protocol, args.data, require_approval=False)
    telemetry_summary = verify_telemetry(telemetry_path, report["gpu"],
                                         expected_start=report["telemetry_started_at_utc"],
                                         expected_end=report["telemetry_ended_at_utc"])
    for row in report["results"]:
        try:
            row["gpu_telemetry"] = verify_telemetry(telemetry_path, report["gpu"], expected_start=row["started_at_utc"],
                                                    expected_end=row["completed_at_utc"], restrict_to_window=True)
        except (ValueError, RuntimeError) as error:
            row["gpu_telemetry"] = {"coverage_complete": False, "error": str(error)}
    ready = telemetry_summary["coverage_complete"] and all(r["gpu_telemetry"]["coverage_complete"] for r in report["results"])
    report.update(complete=ready, ready_for_launch_review=ready,
                  completed_at_utc=now(), combined_median_epoch_seconds=totals,
                  recommended_workers=min(w for w in totals if totals[w] <= totals[best] * 1.02),
                  worker_selection_rule="Minimize sum of CNN/ViT median full-epoch seconds; within 2% use fewer workers. Trial timing includes model/optimizer first update, loading, transfers and training metrics; excludes model construction, separately recorded initial loader startup and optional profiler.",
                  telemetry=telemetry_summary)
    write_report(args.output, report)
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
