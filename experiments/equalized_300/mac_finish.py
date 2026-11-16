"""Finish the Mac queue with independent metrics, native MPS maps and publication.

Waits for the already-running GPU worker. It never retrains a cell or competes
with that worker for the GPU. Historical checkpoints and reports stay unchanged.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

from .data import read, save, sha
from .worker import ROOT
from .windows_audit_fresh import audit_fresh


def numpy_metrics(logits, targets, scores):
    """Independent NumPy confusion math, rank-sum AUC and float64 log-loss."""
    y = np.asarray(targets, dtype=np.int64)
    z = np.asarray(logits, dtype=np.float64)
    p = z.argmax(1)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    not_f1 = 2 * tn / max(2 * tn + fp + fn, 1)
    order = np.argsort(scores, kind="stable")
    values = scores[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(y), dtype=np.float64)
    ranks[order] = np.repeat((starts + 1 + ends) / 2, ends - starts)
    positives, negatives = int(y.sum()), int((y == 0).sum())
    auc = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    shifted = z - z.max(axis=1, keepdims=True)
    log_probability = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return {"accuracy": (tp + tn) / len(y), "balanced_accuracy": (recall + specificity) / 2,
            "cat_precision": tp / max(tp + fp, 1), "cat_recall": recall,
            "not_cat_recall": specificity, "cat_f1": f1, "not_cat_f1": not_f1,
            "macro_f1": (f1 + not_f1) / 2, "roc_auc": float(auc),
            "cross_entropy": float(-log_probability[np.arange(len(y)), y].mean())}


def audit_all_metrics(work, names):
    checked = []
    for name in names:
        folder = work / "runs" / name
        result = read(folder / "result.json")
        for look in result["looks"]:
            path = folder / look["prediction_path"]
            if sha(path) != look["prediction_sha256"]:
                raise ValueError("Prediction bytes changed before metric recomputation")
            with np.load(path, allow_pickle=False) as arrays:
                actual = numpy_metrics(arrays["logits"], arrays["targets"], arrays["scores"])
            for key, value in actual.items():
                tolerance = max(2e-6, abs(value) * 2e-6) if key == "cross_entropy" else 1e-12
                if not math.isfinite(value) or abs(value - look["metrics"][key]) > tolerance:
                    raise ValueError(f"Independent metric mismatch: {name}/{look['epoch']}/{key}")
            checked.append({"run": name, "epoch": look["epoch"], "prediction_sha256": sha(path), "metrics": actual})
    return {"complete": True, "prediction_sets": len(checked), "rows_per_set": 5996,
            "method": "Independent NumPy confusion formulas, tied-score rank-sum AUC, float64 log-sum-exp loss",
            "checks": checked}


def publish(paths, work, message="Publish audited Mac 300-epoch cells and native MPS explanations"):
    """Use an isolated Git worktree so user edits/staging are never included."""
    checkout = work / "publication-checkout"
    if checkout.exists():
        raise RuntimeError("Existing publication checkout needs inspection")
    for attempt in range(3):
        subprocess.run(["git", "fetch", "origin"], cwd=ROOT, check=True)
        subprocess.run(["git", "worktree", "add", "--detach", str(checkout), "origin/main"], cwd=ROOT, check=True)
        try:
            for relative in paths:
                source, target = ROOT / relative, checkout / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.is_dir():
                    shutil.copytree(source, target, dirs_exist_ok=True)
                else:
                    shutil.copyfile(source, target)
            subprocess.run(["git", "add", "--", *paths], cwd=checkout, check=True)
            subprocess.run(["git", "diff", "--cached", "--check"], cwd=checkout, check=True)
            if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=checkout).returncode == 0:
                return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
            subprocess.run(["git", "commit", "-m", message], cwd=checkout, check=True)
            result = subprocess.run(["git", "push", "origin", "HEAD:main"], cwd=checkout)
            if result.returncode == 0:
                return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
        finally:
            # The isolated checkout contains only committed publication copies.
            subprocess.run(["git", "worktree", "remove", str(checkout)], cwd=ROOT, check=True)
    raise RuntimeError("Publication push raced remote updates three times")


def run(args):
    work = args.work.resolve()
    ownership = read(args.ownership)
    names = sorted(k for k, v in ownership["runs"].items() if v == "mac")
    report = ROOT / "reports/equalized_300_20261115"
    state = work / "mac-pipeline-state.json"
    deadline = time.monotonic() + 48 * 3600
    save(state, {"phase": "waiting_for_quality", "quality_pid": args.quality_pid})
    while not (work / "mac-queue-complete.json").exists():
        try:
            os.kill(args.quality_pid, 0)
        except ProcessLookupError:
            raise RuntimeError("Mac GPU worker exited before completing its assigned cells")
        if time.monotonic() >= deadline:
            raise TimeoutError("Mac quality queue did not finish within 48 hours")
        time.sleep(15)
    while (work / "worker-mac.lock").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Completed Mac worker did not release its GPU lock")
        time.sleep(1)
    save(state, {"phase": "independent_cpu_audit", "runs": names})
    audit = audit_fresh(work, args.cache, args.ownership, "mac")
    save(report / "mac-fresh-run-audit.json", audit)
    save(report / "mac-all-metrics-audit.json", audit_all_metrics(work, names))
    save(state, {"phase": "native_mps_replay_and_explanations", "runs": names})
    sample = report / "explanation-sample.json"
    subprocess.run([sys.executable, "-u", "-m", "experiments.equalized_300.explain",
                    "--host", "mac", "--cache", str(args.cache), "--sample", str(sample),
                    "--work", str(work), "--run", *[str(work / "runs" / name) for name in names]], cwd=ROOT, check=True)
    save(state, {"phase": "rendering_gallery"})
    subprocess.run([sys.executable, "-m", "experiments.equalized_300.windows_build_gallery",
                    "--explanations", str(work / "explanations"), "--sample", str(sample),
                    "--output", str(report / "mac-gallery")], cwd=ROOT, check=True)
    gallery = read(report / "mac-gallery/index.json")
    if gallery["checkpoint_sets"] != 2 * len(names):
        raise ValueError("Mac endpoint heatmap coverage is incomplete")
    for image in (report / "mac-gallery").glob("*.jpg"):
        with Image.open(image) as decoded:
            decoded.load()
            if min(decoded.size) < 800:
                raise ValueError("Gallery figure unexpectedly small")
    for name in names:
        source = work / "runs" / name
        target = report / "mac-runs" / name
        target.mkdir(parents=True, exist_ok=True)
        result = read(source / "result.json")
        files = {"result.json", "inputs.json", "history.json", "last-ack.json",
                 f"predictions-e{result['best']['epoch']:04d}.npz", "predictions-e0300.npz"}
        for filename in files:
            shutil.copyfile(source / filename, target / filename)
    completion = {"mac_training_complete": True, "runs": names, "run_count": len(names),
                  "checkpoint_sets": gallery["checkpoint_sets"], "example_panels": 16 * gallery["checkpoint_sets"],
                  "all_epoch_orders_and_metrics_audited": True, "native_mps_replays_complete": True,
                  "all_gallery_images_decoded": True, "visual_review": "pending independent inspection",
                  "ownership_sha256": sha(args.ownership), "gallery_sha256": sha(report / "mac-gallery/index.json"),
                  "whole_study_complete": False,
                  "scope": "Mac11 of42fresh cells; Windows31 and historical12 remain separate audit/publication responsibilities."}
    save(report / "mac-native-explanations-complete.json", completion)
    save(report / "mac-status.json", {"phase": "mac_complete_awaiting_combined_review", **completion})
    save(state, {"phase": "publishing_mac_artifacts"})
    paths = ["reports/equalized_300_20261115/" + name for name in
             ("mac-fresh-run-audit.json", "mac-all-metrics-audit.json", "mac-native-explanations-complete.json",
              "mac-status.json", "mac-gallery", "mac-runs")]
    commit = publish(paths, work)
    save(state, {"phase": "mac_complete_and_published", "commit": commit, **completion})
    print(json.dumps({"mac_complete_and_published": True, "commit": commit, "checkpoint_sets": gallery["checkpoint_sets"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ownership", type=Path, required=True)
    parser.add_argument("--quality-pid", type=int, required=True)
    arguments = parser.parse_args()
    try:
        run(arguments)
    except BaseException as error:
        save(arguments.work / "mac-pipeline-state.json", {"phase": "failed", "type": type(error).__name__,
             "message": str(error), "traceback": traceback.format_exc()})
        raise
