"""Pure CPU analysis. `plan` reads no scores; `run` requires all twelve runs.

No common.py, torch, model, image, confirmation, or test imports are used here.
"""
from pathlib import Path
import argparse
import ast
import datetime
import hashlib
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


W = Path(__file__).resolve().parent
ROOT = W.parents[1]
OLD = ROOT / "work/subset-search-20261029"
OUT = ROOT / "reports/long_horizon_vit_20261029"
REFERENCE = ROOT / "work/efficientnet-data-scaling-20261029/analyze_scaling.py"
REFERENCE_SHA = "d7360ed6b6e56d2014fc3c6d487fddaa45554a64e8bf46436d849e01db6383f6"
MILESTONES = (20, 50, 100, 200, 300)
LOOKS = tuple(sorted(set(range(10, 301, 10)) |
                     {m - d for m in MILESTONES for d in (1, 2)}))
ARCHES = ("deit_tiny", "efficientnet_b0")
SIZES = (5000, 10000, 19994)
SEEDS = (42, 123)
BOOTSTRAPS, BOOTSTRAP_SEED = 2000, 20261029
LABEL = {"deit_tiny": "DeiT-Tiny recipe", "efficientnet_b0": "EfficientNet-B0 recipe"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == value, f"Preserve existing different analysis artifact: {path}"
        return
    temporary = path.with_name(path.name + ".tmp")
    assert not temporary.exists()
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _inventory(protocol):
    inventory = protocol["inventory"]
    assert len(inventory) == 12 and len({c["name"] for c in inventory}) == 12
    assert {(c["architecture"], c["train_size"], c["seed"]) for c in inventory} == {
        (a, n, s) for a in ARCHES for n in SIZES for s in SEEDS}
    for cfg in inventory:
        assert Path(cfg["name"]).name == cfg["name"] and cfg["name"] not in (".", "..")
        assert cfg["horizon"] == cfg["epochs"] == 300 and cfg["batch"] == 64
        assert cfg["size"] == 224 and cfg["interpolation"] == "bicubic"
    return inventory


def plan():
    protocol = read(W / "protocol.json")
    value = {"schema": "long_horizon_analysis_plan_v1", "inventory": _inventory(protocol),
             "analysis_source_sha256": sha(__file__), "metric_reference_sha256": REFERENCE_SHA,
             "protocol_sha256": sha(W / "protocol.json"),
             "data_ready_sha256": sha(W / "data-ready.json"),
             "look_epochs": list(LOOKS), "milestones": list(MILESTONES),
             "primary": "For each fixed milestone, mean per-seed BA over its last three consecutive epochs, then mean the two seed metrics. Raw argmax; never an ensemble or best-of-looks primary.",
             "secondary": "Recomputed AUC/recall/FPR and earliest strict best BA among exactly40 looks are descriptive, separately labeled.",
             "bootstrap": {"repeats": BOOTSTRAPS, "seed": BOOTSTRAP_SEED,
                 "strata": "Five cat primary classes281..285, all dogs151..268, other negatives.",
                 "resampling": "Within each stratum independently sample its original count of photo IDs with replacement, one shared draw across all30 cells/epochs/seeds. Average per-photo correctness over three epochs and two fixed seeds before computing BA.",
                 "interval": "Pointwise95% percentile; conditional on fixed training membership/models/two seeds and reused tuning mixture, not seed-population or multiplicity-adjusted inference."},
             "comparisons": ["Within each family, adjacentN changes at300 (4).",
                 "Within each family/N,20-to300 changes (6).",
                 "DeiT-minus-EfficientNet at300 for eachN (3)."],
             "policy": "All12 completed trajectories required; audit failures publish all-cell status and no score tables/plots. No outcome pruning, threshold search, new GPU evaluation, confirmation or official-test access."}
    assert sha(REFERENCE) == REFERENCE_SHA
    plan_path = W / "analysis-plan.json"
    if plan_path.exists():
        existing = read(plan_path)
        assert all(existing[key] == item for key, item in value.items()), "Existing analysis plan differs"
        return existing
    value["registered_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    value["quality_started_at_registration"] = (W / "runs").exists()
    value["registration_scope"] = "This plan command reads no quality scores. Scientific choices follow the frozen protocol; executable registration may occur after training starts."
    save_new(plan_path, value)
    return value


def load_cpu_helpers():
    assert sha(REFERENCE) == REFERENCE_SHA
    tree = ast.parse(REFERENCE.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "metrics")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(REFERENCE), "exec"), namespace)
    sampler_path = ROOT / "data/imagenet128.py"
    sampler_tree = ast.parse(sampler_path.read_text(encoding="utf-8"))
    sampler = next(n for n in sampler_tree.body if isinstance(n, ast.ClassDef) and n.name == "FullCoverageBatches")
    scheduler_tree = ast.parse((W / "common.py").read_text(encoding="utf-8"))
    scheduler = next(n for n in scheduler_tree.body if isinstance(n, ast.FunctionDef) and n.name == "learning_rate")
    pure = {"np": np, "math": math, "Sampler": object}
    exec(compile(ast.Module(body=[sampler, scheduler], type_ignores=[]), "<frozen-CPU-sampler-schedule>", "exec"), pure)
    return namespace["metrics"], pure["FullCoverageBatches"], pure["learning_rate"]


def supplemented_metrics(reference, y, z, scores, labels):
    result = reference(y, z, scores, labels)
    predictions = z.argmax(1)
    positive, negative = y == 1, y == 0
    result.update(tp=int(((predictions == 1) & positive).sum()),
                  fn=int(((predictions == 0) & positive).sum()),
                  tn=int(((predictions == 0) & negative).sum()),
                  fp=int(((predictions == 1) & negative).sum()), images=len(y),
                  accuracy=float((predictions == y).mean()), positive_prevalence=float(positive.mean()))
    order = np.argsort(-scores, kind="stable")
    yy, ss = y[order], scores[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(y) - 1]
    tp = np.cumsum(yy)[ends]
    recall = tp / positive.sum()
    result["average_precision"] = float(np.sum(np.diff(np.r_[0., recall]) * tp / (ends + 1)))
    logits = z.astype(np.float64)
    result["cross_entropy"] = float(np.mean(np.logaddexp(logits[:, 0], logits[:, 1]) - logits[np.arange(len(y)), y]))
    return result


def compare_metrics(actual, recorded):
    for key, value in actual.items():
        assert key in recorded, f"Missing recorded metric: {key}"
        tolerance = 1e-6 if key == "cross_entropy" else 1e-12
        assert abs(value - recorded[key]) <= tolerance, (key, value, recorded[key])


def check_proof(proof):
    assert proof["all_finite"] is True and proof["dtype"] == "float32" and proof["device"] == "cuda"
    assert proof["shape"] == [5996, 2]
    for key, value in {"rows": 5996, "batch_size": 64, "batches": 94}.items():
        assert type(proof[key]) is int and proof[key] == value
    assert proof["actual_batch_sizes"] == [64] * 93 + [44]
    assert all(type(n) is int for n in proof["actual_batch_sizes"])
    assert "before loss/softmax/argmax" in proof["semantics"]


def bootstrap_primary(values, y, labels, repeats=BOOTSTRAPS, seed=BOOTSTRAP_SEED):
    """values[cell, photo] averages correctness, preserving all model dependence."""
    assert values.ndim == 2 and values.shape[1] == len(y) == len(labels)
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
    positive = y == 1
    assert positive.any() and (~positive).any()
    strata = [np.flatnonzero(labels == c) for c in range(281, 286)]
    dogs = (~positive) & (labels >= 151) & (labels <= 268)
    strata += [np.flatnonzero(dogs), np.flatnonzero((~positive) & (~dogs))]
    assert all(len(s) for s in strata)
    assert np.array_equal(np.sort(np.concatenate(strata)), np.arange(len(y)))
    weights = np.where(positive, .5 / positive.sum(), .5 / (~positive).sum())
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(values)), dtype=np.float64)
    for start in range(0, repeats, 64):
        count = min(64, repeats - start)
        sampled = np.zeros((count, len(y)), dtype=np.float64)
        for row in range(count):
            for stratum in strata:
                chosen = rng.choice(stratum, size=len(stratum), replace=True)
                sampled[row] += np.bincount(chosen, minlength=len(y))
        draws[start:start + count] = (sampled * weights) @ values.T
    return values @ weights, draws, [len(s) for s in strata]


def _scalar_status(inventory):
    return [{"config": cfg, "result_present": (W / "runs" / cfg["name"] / "result.json").exists(),
             "last_ack_present": (W / "runs" / cfg["name"] / "last-ack.json").exists()}
            for cfg in inventory]


def run():
    protocol, ready, analysis_plan = read(W / "protocol.json"), read(W / "data-ready.json"), read(W / "analysis-plan.json")
    inventory = _inventory(protocol)
    assert analysis_plan["analysis_source_sha256"] == sha(__file__)
    assert analysis_plan["protocol_sha256"] == sha(W / "protocol.json") == ready["protocol_sha256"]
    assert analysis_plan["data_ready_sha256"] == sha(W / "data-ready.json")
    assert analysis_plan["inventory"] == inventory and analysis_plan["look_epochs"] == list(LOOKS)
    assert not (OUT / "results.json").exists(), "Preserve already published analysis"
    if not (W / "complete.json").exists():
        save_new(OUT / "incomplete-audit.json", {"passed": False, "scope": "No scores read before complete quality.",
                 "inventory": _scalar_status(inventory), "failure_receipt_present": (W / "failure.json").exists()})
        raise RuntimeError("All twelve quality runs must finish before score analysis")

    complete, quality = read(W / "complete.json"), read(W / "quality-runs-complete.json")
    assert complete["complete"] is True and quality["complete"] is True
    assert complete["quality_runs_sha256"] == sha(W / "quality-runs-complete.json")
    assert complete["budget_ledger_sha256"] == sha(W / "budget-ledger.json")
    assert complete["gpu_telemetry_sha256"] == sha(W / "gpu-telemetry.jsonl")
    assert quality["data_ready_sha256"] == sha(W / "data-ready.json")
    assert quality["quality_go_sha256"] == sha(W / "quality-go.json")
    assert len(quality["runs"]) == 12 and [x["config"] for x in quality["runs"]] == inventory
    reference, sampler_class, scheduler = load_cpu_helpers()
    dependencies = {}

    def bind(path, digest=None):
        path = Path(path)
        actual = sha(path)
        if digest is not None:
            assert actual == digest, f"Artifact hash differs: {path}"
        dependencies[path.relative_to(ROOT).as_posix()] = actual

    for path in (W / "complete.json", W / "quality-runs-complete.json", W / "quality-go.json",
                 W / "budget-ledger.json", W / "gpu-telemetry.jsonl", W / "protocol.json",
                 W / "data-ready.json", W / "analysis-plan.json", W / "common.py",
                 W / "long_train.py", Path(__file__), REFERENCE, ROOT / "data/imagenet128.py"):
        bind(path)
    for name, digest in ready["frozen_files"].items():
        if "/cache/" not in name:
            bind(ROOT / name, digest)
    folds = np.load(W / "folds.npz")
    bind(W / "folds.npz", ready["folds_sha256"])
    source_ids = np.load(OLD / "selected-ids.npy")
    source_labels = np.load(OLD / "selected-source-labels.npy", mmap_mode="r")
    tune_ids = folds["tune"]
    assert len(tune_ids) == len(np.unique(tune_ids)) == 5996
    positions = np.searchsorted(source_ids, tune_ids)
    assert np.array_equal(source_ids[positions], tune_ids)
    tune_labels = source_labels[positions]
    tune_y = np.isin(tune_labels, range(281, 286)).astype(np.int64)
    coverage = {}
    for n in SIZES:
        train_ids = folds[f"train_{n}"]
        p = np.searchsorted(source_ids, train_ids)
        assert np.array_equal(source_ids[p], train_ids) and len(np.unique(train_ids)) == n
        assert not np.intersect1d(train_ids, tune_ids).size
        targets = np.isin(source_labels[p], range(281, 286)).astype(np.int64)
        for seed in SEEDS:
            sampler = sampler_class(targets, 64, seed=seed)
            for epoch in range(1, 301):
                sampler.set_epoch(epoch - 1)
                batches = list(sampler)
                visited = np.concatenate(batches).astype(np.int64)
                assert len(batches) == math.ceil(n / 64) and len(visited) == len(np.unique(visited)) == n
                raw = train_ids[visited].astype("<i8")
                coverage[n, seed, epoch] = hashlib.sha256(raw.tobytes()).hexdigest()

    audited, failed, per_seed = [], [], {}
    correct = {}
    for job in quality["runs"]:
        cfg = job["config"]
        folder = W / "runs" / cfg["name"]
        try:
            result_path = folder / "result.json"
            bind(result_path, job["result_sha256"])
            result = read(result_path)
            n, seed, arch = cfg["train_size"], cfg["seed"], cfg["architecture"]
            expected_inputs = {"config": cfg, "provenance_hash": sha(W / "data-ready.json"),
                               "trainer_sha256": sha(W / "long_train.py"),
                               "look_epochs": list(LOOKS), "milestones": list(MILESTONES)}
            assert result["complete"] is True and result["inputs"] == expected_inputs and result["config"] == cfg
            assert result["epochs"] == result["trained_epochs"] == 300 and result["scratch"] is True
            assert result["weight_kind"] == "raw" and result["no_confirmation_or_official_test_access"] is True
            assert result["parameters"] == (5524802 if arch == "deit_tiny" else 4010110)
            assert result["optimizer_updates"] == 300 * math.ceil(n / 64)
            assert result["image_presentations"] == 300 * n and result["look_epochs"] == list(LOOKS)
            required_files = {"inputs.json", "config.json", "history.jsonl", "best.pt", "last.pt", "last-ack.json"}
            required_files |= {f"{prefix}-e{epoch:04d}.{suffix}" for epoch in LOOKS
                               for prefix, suffix in (("predictions", "npz"), ("look", "json"))}
            required_files |= {f"{prefix}-e{epoch:04d}.pt" for epoch in MILESTONES for prefix in ("model", "fullstate")}
            assert set(result["files_sha256"]) == required_files
            discovered = {p.name for p in folder.iterdir() if p.is_file() and
                          (p.name.startswith(("predictions-e", "look-e", "model-e", "fullstate-e"))
                           or p.name.endswith((".tmp", ".partial")))}
            assert discovered <= required_files, "Unexpected/unacknowledged scientific artifact"
            for name, digest in result["files_sha256"].items():
                assert Path(name).name == name and name not in (".", "..")
                bind(folder / name, digest)
            assert read(folder / "inputs.json") == expected_inputs
            config_record = read(folder / "config.json")
            assert config_record["inputs"] == expected_inputs and config_record["scratch"] is True
            count = np.bincount(np.isin(source_labels[np.searchsorted(source_ids, folds[f"train_{n}"])], range(281, 286)), minlength=2)
            assert config_record["class_counts"] == count.tolist()
            assert np.allclose(config_record["class_weights"], n / (2 * count), rtol=1e-7, atol=1e-7)
            ack = read(folder / "last-ack.json")
            assert ack["epoch"] == 300 and ack["global_steps"] == result["optimizer_updates"]
            assert ack["checkpoint_sha256"] == result["last_checkpoint_sha256"] == sha(folder / "last.pt")
            assert ack["history_sha256"] == sha(folder / "history.jsonl")
            assert ack["trainer_sha256"] == expected_inputs["trainer_sha256"] and ack["provenance_hash"] == expected_inputs["provenance_hash"]
            history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
            assert [h["epoch"] for h in history] == list(range(1, 301))
            for h in history:
                epoch, steps = h["epoch"], math.ceil(n / 64)
                assert h["steps"] == steps and h["global_steps"] == epoch * steps
                assert h["coverage_rows"] == h["coverage_unique"] == n
                assert h["training_ID_order_sha256"] == coverage[n, seed, epoch]
                assert abs(h["lr"] - scheduler(cfg, epoch - 1, steps - 1, steps)) < 1e-15
                assert all(math.isfinite(h[k]) for k in ("weighted_train_loss", "gradient_norm_mean", "gradient_norm_max", "clipped_batch_fraction", "train_s", "elapsed_s"))
                assert 0 <= h["clipped_batch_fraction"] <= 1 and h["gradient_norm_mean"] >= 0
                assert h["weighted_train_loss"] >= 0 and h["train_s"] > 0
                if epoch not in LOOKS:
                    assert h["tune"] is None and h["new_best"] is False
            assert len(result["looks"]) == 40 and [x["epoch"] for x in result["looks"]] == list(LOOKS)
            looks, predictions = [], {}
            best_score, best_epoch = -1., None
            for look in result["looks"]:
                epoch = look["epoch"]
                assert read(folder / f"look-e{epoch:04d}.json") == look
                assert look["prediction_path"] == f"predictions-e{epoch:04d}.npz"
                assert look["prediction_sha256"] == result["files_sha256"][look["prediction_path"]]
                assert look["weight_kind"] == "raw"
                check_proof(look["raw_logit_proof"])
                with np.load(folder / look["prediction_path"], allow_pickle=False) as a:
                    y, z, scores, labels, raw_ids = (a[k] for k in ("targets", "logits", "scores", "source_labels", "raw_ids"))
                    assert z.dtype == np.float32 and z.shape == (5996, 2) and np.isfinite(z).all()
                    assert np.array_equal(raw_ids, tune_ids) and np.array_equal(y, tune_y) and np.array_equal(labels, tune_labels)
                    assert scores.shape == (5996,) and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
                    assert np.array_equal(a["predictions"], z.argmax(1))
                    shifted = z.astype(np.float64) - z.max(1, keepdims=True)
                    probability = np.exp(shifted)
                    assert np.max(np.abs(probability[:, 1] / probability.sum(1) - scores)) <= 1e-6
                    computed = supplemented_metrics(reference, y, z, scores, labels)
                    predictions[epoch] = (z.argmax(1) == y).astype(np.float64)
                compare_metrics(computed, look["metrics"])
                compare_metrics(computed, history[epoch - 1]["tune"])
                improved = computed["balanced_accuracy"] > best_score
                assert improved == look["new_best"] == history[epoch - 1]["new_best"]
                if improved:
                    best_score, best_epoch = computed["balanced_accuracy"], epoch
                looks.append({"epoch": epoch, "metrics": computed})
            assert result["best"]["epoch"] == best_epoch and abs(result["best"]["balanced_accuracy"] - best_score) < 1e-12
            assert result["best"]["checkpoint_path"] == "best.pt" and result["best"]["checkpoint_sha256"] == sha(folder / "best.pt")
            milestones = []
            assert [m["epoch"] for m in result["milestones"]] == list(MILESTONES)
            for m, saved in zip(MILESTONES, result["milestones"]):
                rows = [x for x in looks if m - 2 <= x["epoch"] <= m]
                assert [x["epoch"] for x in rows] == list(range(m - 2, m + 1))
                means = {k: float(np.mean([x["metrics"][k] for x in rows])) for k in
                         ("balanced_accuracy", "roc_auc", "recall", "dog_false_positive_rate", "other_false_positive_rate")}
                assert saved["primary_epochs"] == list(range(m - 2, m + 1))
                assert abs(saved["primary_last3_BA"] - means["balanced_accuracy"]) < 1e-12
                assert abs(saved["primary_last3_AUC"] - means["roc_auc"]) < 1e-12
                assert saved["model_path"] == f"model-e{m:04d}.pt" and saved["fullstate_path"] == f"fullstate-e{m:04d}.pt"
                assert saved["model_path"] in result["files_sha256"] and saved["fullstate_path"] in result["files_sha256"]
                correct[arch, n, seed, m] = np.mean([predictions[e] for e in range(m - 2, m + 1)], axis=0)
                per_seed[arch, n, seed, m] = means
                milestones.append({"epoch": m, "mean_last3_metrics": means})
            audited.append({"config": cfg, "passed": True, "looks": looks, "milestones": milestones,
                            "best40": {"epoch": best_epoch, "balanced_accuracy": best_score},
                            "result_sha256": job["result_sha256"], "file_count": len(result["files_sha256"])})
        except Exception as error:
            failed.append({"config": cfg, "passed": False, "error_type": type(error).__name__, "message": str(error)})
    if failed:
        save_new(OUT / "artifact-audit-failed.json", {"passed": False, "inventory_count": 12,
                 "passed_runs": [{"config": a["config"], "passed": True} for a in audited],
                 "failed_runs": failed, "results_published": False})
        raise AssertionError(f"Artifact audit failed for {len(failed)} of twelve runs")
    assert len(audited) == 12
    keys = [(a, n, m) for a in ARCHES for n in SIZES for m in MILESTONES]
    values = np.stack([np.mean([correct[a, n, s, m] for s in SEEDS], axis=0) for a, n, m in keys])
    point, draws, stratum_counts = bootstrap_primary(values, tune_y, tune_labels)
    groups = []
    for column, (arch, n, milestone) in enumerate(keys):
        seed_values = [{"seed": s, **per_seed[arch, n, s, milestone]} for s in SEEDS]
        assert abs(point[column] - np.mean([v["balanced_accuracy"] for v in seed_values])) < 1e-12
        groups.append({"architecture": arch, "train_size": n, "epoch": milestone,
                       "primary_BA_mean": float(point[column]), "per_seed_mean_last3_metrics": seed_values,
                       "primary_BA_photo_percentile95": np.quantile(draws[:, column], [.025, .975]).tolist(),
                       "AUC_mean_descriptive": float(np.mean([v["roc_auc"] for v in seed_values]))})

    def contrast(kind, left, right):
        a, b = keys.index(left), keys.index(right)
        by_seed = {str(s): per_seed[*left[:2], s, left[2]]["balanced_accuracy"] -
                   per_seed[*right[:2], s, right[2]]["balanced_accuracy"] for s in SEEDS}
        delta = float(point[a] - point[b])
        assert abs(delta - np.mean(list(by_seed.values()))) < 1e-12
        return {"kind": kind, "left": list(left), "right": list(right),
                "primary_BA_delta_mean": delta, "primary_BA_delta_by_seed": by_seed,
                "paired_photo_percentile95": np.quantile(draws[:, a] - draws[:, b], [.025, .975]).tolist()}

    comparisons = [contrast("adjacent_N_at300", (a, big, 300), (a, small, 300))
                   for a in ARCHES for small, big in zip(SIZES[:-1], SIZES[1:])]
    comparisons += [contrast("epoch20_to300", (a, n, 300), (a, n, 20)) for a in ARCHES for n in SIZES]
    comparisons += [contrast("DeiT_minus_EfficientNet_at300", (ARCHES[0], n, 300), (ARCHES[1], n, 300)) for n in SIZES]
    assert len(comparisons) == 13
    for name, digest in dependencies.items():
        assert sha(ROOT / name) == digest, f"Analysis input changed: {name}"
    OUT.mkdir(parents=True, exist_ok=True)
    draw_path = OUT / "primary-bootstrap-draws.npz"
    assert not draw_path.exists()
    np.savez(draw_path, draws=draws, cell_keys=np.asarray([json.dumps(k) for k in keys]))
    result = {"complete": True, "scope": "Prespecified exploratory raw fixed300-horizon pipelines on reused5996 tuning photos; no new test or deployment.",
              "groups": groups, "runs": audited, "comparisons": comparisons,
              "bootstrap": {**analysis_plan["bootstrap"], "stratum_counts": stratum_counts,
                            "draws_sha256": sha(draw_path)},
              "analysis_source_sha256": sha(__file__), "analysis_plan_sha256": sha(W / "analysis-plan.json"),
              "metric_reference_sha256": REFERENCE_SHA, "input_artifact_sha256": dependencies,
              "limitations": ["Conditional on one training membership and two fixed seeds; not population-seed or multiplicity-adjusted confidence.",
                  "Reused tuning and forty scoring looks; selected best40 is secondary and optimistic, never primary.",
                  "Different frozen family recipes and unequal compute do not isolate architecture-only causality.",
                  "Within300-schedule milestones are not independently optimized short-horizon runs; old20 versusnew300 also changes recipe/schedule.",
                  "Data size and update count co-vary. No100k/1m forecast or convergence guarantee.",
                  "Primary labels are not verified any-visible-cat annotation; scores are uncalibrated.",
                  "Checkpoint files were hash-audited without torch/tensor parsing. Independent training review owns optimizer/RNG/tensor-finiteness proof.",
                  "Coverage sampler was independently reconstructed and matched saved actual-order digests. No new model forward or image-cache rehash occurred."]}
    save_new(OUT / "results.json", result)
    audit = {"passed": True, "runs": 12, "epochs": 3600, "updates": 658800,
             "looks_per_run": 40, "prediction_sets": 480, "prediction_rows": 480 * 5996,
             "canonical_IDs_labels_F32_finiteness_rawargmax_metrics_ack_hashes": True,
             "sampler_order_digests_matched_epochs": 3600, "bootstrap_cells": 30,
             "prespecified_comparisons": 13, "results_sha256": sha(OUT / "results.json"),
             "analysis_source_sha256": sha(__file__), "actual_GPU_or_model_calls": False,
             "prior_failure_receipt_sha256": sha(W / "failure.json") if (W / "failure.json").exists() else None}
    save_new(OUT / "artifact-audit.json", audit)
    plot(groups)
    save_new(OUT / "analysis-artifacts.json", {"results_sha256": sha(OUT / "results.json"),
             "files": {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "analysis-artifacts.json"}})
    return audit


def plot(groups):
    colors = {"deit_tiny": "#6b5ca5", "efficientnet_b0": "#168778"}
    low = max(0., min(40., min(g["primary_BA_photo_percentile95"][0] for g in groups) * 100 - 5))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, n in zip(axes, SIZES):
        for arch in ARCHES:
            rows = [g for g in groups if g["architecture"] == arch and g["train_size"] == n]
            y = np.array([g["primary_BA_mean"] for g in rows]) * 100
            ci = np.array([g["primary_BA_photo_percentile95"] for g in rows]) * 100
            ax.plot(MILESTONES, y, color=colors[arch], marker="o", label=LABEL[arch])
            ax.vlines(MILESTONES, ci[:, 0], ci[:, 1], color=colors[arch], linewidth=1.2)
            for seed in SEEDS:
                sy = [next(v["balanced_accuracy"] for v in g["per_seed_mean_last3_metrics"] if v["seed"] == seed) * 100 for g in rows]
                ax.scatter(MILESTONES, sy, s=12, color=colors[arch], alpha=.4)
        ax.set(title=f"{n:,} training photos", xlabel="Epoch in fixed300 schedule", ylim=(low, 100))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean last-three-epoch tuning BA (%)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Observed training trajectories; all twelve runs included")
    fig.text(.5, .01, "Raw models • mean of two seed metrics, not an ensemble • pointwise conditional95% photo intervals\nSame5,996 reused tuning photos • lines guide the eye • no fresh-test or population-seed interval", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .10, 1, .94])
    for suffix in ("png", "pdf"):
        assert not (OUT / f"trajectories.{suffix}").exists()
        fig.savefig(OUT / f"trajectories.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for arch in ARCHES:
        rows = [next(g for g in groups if (g["architecture"], g["train_size"], g["epoch"]) == (arch, n, 300)) for n in SIZES]
        y = np.array([g["primary_BA_mean"] for g in rows]) * 100
        ci = np.array([g["primary_BA_photo_percentile95"] for g in rows]) * 100
        ax.plot(SIZES, y, color=colors[arch], marker="o", label=LABEL[arch])
        ax.vlines(SIZES, ci[:, 0], ci[:, 1], color=colors[arch], linewidth=1.2)
        for seed in SEEDS:
            ax.scatter(SIZES, [next(v["balanced_accuracy"] for v in g["per_seed_mean_last3_metrics"] if v["seed"] == seed) * 100 for g in rows], s=15, color=colors[arch], alpha=.4)
    ax.set(xticks=SIZES, xticklabels=[f"{n:,}" for n in SIZES], ylim=(low, 100), xlabel="Unique training photos", ylabel="Mean epochs298–300 tuning BA (%)", title="300-epoch endpoints under each frozen family recipe")
    ax.grid(alpha=.2)
    ax.legend()
    fig.text(.5, .01, "Same5,996 reused tuning IDs • conditional photo intervals • two fixed seeds\nMore data also means more updates; unequal family recipes/compute • no extrapolation", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, .09, 1, 1])
    for suffix in ("png", "pdf"):
        assert not (OUT / f"n_vs_300.{suffix}").exists()
        fig.savefig(OUT / f"n_vs_300.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("plan", "run"))
    parser.add_argument("--plan", action="store_true", help="Alias for the score-free plan command")
    args = parser.parse_args()
    if args.plan:
        assert args.mode in (None, "plan")
    mode = "plan" if args.plan else args.mode
    if mode is None:
        parser.error("Choose plan, --plan, or run")
    try:
        outcome = plan() if mode == "plan" else run()
    except Exception as error:
        if mode == "run":
            save_new(OUT / "analysis-failure.json", {"passed": False,
                "error_type": type(error).__name__, "message": str(error),
                "inventory": _scalar_status(_inventory(read(W / "protocol.json")))})
        raise
    print(json.dumps(outcome, indent=2, allow_nan=False))
