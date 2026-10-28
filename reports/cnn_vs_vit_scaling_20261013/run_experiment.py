"""Run the fixed 1,000- then 10,000-image comparison without changing the models.

Run from the project root with .venv/bin/python. The experiment records its
image lists and settings before training, then calls the existing entry points.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from data.cat_data import build_dataset, dataset_summary
from training.train import write_manifest

SIZES = (1000, 10000)
MODELS = ("cnn", "vit")
DATE = "20261013"
SEED = 42


def now():
    return datetime.now(ZoneInfo("America/New_York")).isoformat()


def save(name, data):
    temporary = OUT / (name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(OUT / name)


def check_image(item):
    path, split, target = item
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        image.convert("RGB").load()
    return {"path": str(path), "split": split, "target": target,
            "sha256": digest, "bytes": path.stat().st_size}


def manifest_digest(dataset):
    # Match write_manifest's CSV format without mutating a recorded manifest.
    import io
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["path", "target"])
    writer.writerows(dataset.samples)
    return hashlib.sha256(stream.getvalue().encode()).hexdigest()


def run_command(stage, args):
    start = time.monotonic()
    save("status.json", {"status": "running", "stage": stage,
                          "started_at": now(), "completed_stages": COMPLETED})
    print(f"START {stage}: {' '.join(args)}", flush=True)
    with (OUT / f"{stage}.log").open("x") as log:
        process = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in process.stdout:
            log.write(line)
            log.flush()
            # Keep the live log compact while preserving full subprocess logs.
            if stage.endswith("train") or line.startswith("# CNN"):
                print(f"[{stage}] {line}", end="", flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f"{stage} exited with {code}; see {stage}.log")
    COMPLETED.append({"stage": stage, "seconds": time.monotonic() - start,
                      "completed_at": now(), "command": args})
    save("completed_stages.json", COMPLETED)
    print(f"DONE {stage}: {COMPLETED[-1]['seconds']:.1f}s", flush=True)


def main():
    if (OUT / "plan.json").exists():
        raise RuntimeError("This experiment already has a plan; preserve it rather than overwrite a run.")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Expected Apple MPS; no silent fallback to slower CPU training.")
    data_root = ROOT / "data/assets/downloaded_images"
    datasets = {f"train_{n}": build_dataset(data_root, "train", 128, n // 2, SEED)
                for n in SIZES}
    datasets.update({s: build_dataset(data_root, s, 128) for s in ("validation", "test")})
    hashes = {}
    for name, dataset in datasets.items():
        expected = int(name.split("_")[1]) if name.startswith("train_") else {"validation": 416, "test": 1232}[name]
        if len(dataset) != expected:
            raise RuntimeError(f"{name}: expected {expected} images, found {len(dataset)}")
        if name.startswith("train_") and dataset.targets.count(1) != expected // 2:
            raise RuntimeError("Training selection is not exactly balanced")
        hashes[name] = write_manifest(dataset, OUT / f"{name}_manifest.csv")
    old = ROOT / "runs/cnn_100_images_seed42_20261007"
    for split, file in (("validation", "validation_manifest.csv"), ("test", "test/manifest.csv")):
        if hashes[split] != hashlib.sha256((old / file).read_bytes()).hexdigest():
            raise RuntimeError(f"{split} differs from the original 100-image comparison")

    # Decode each selected photograph once and check for exact-file leakage.
    items = {}
    for dataset in datasets.values():
        for path, target in dataset.samples:
            items[path] = (path, dataset.split, target)
    print(f"Preflight: checking {len(items):,} selected image files", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        audit = list(pool.map(check_image, items.values()))
    by_digest = {}
    for row in audit:
        by_digest.setdefault(row["sha256"], []).append(row)
    duplicates = [rows for rows in by_digest.values() if len(rows) > 1]
    cross_split = [rows for rows in duplicates if len({r["split"] for r in rows}) > 1]
    conflicting = [rows for rows in duplicates if len({r["target"] for r in rows}) > 1]
    save("image_audit.json", {"decoded_images": len(audit), "files": audit,
                              "exact_duplicate_groups": duplicates,
                              "cross_split_duplicates": cross_split,
                              "conflicting_label_duplicates": conflicting})
    if cross_split or conflicting:
        raise RuntimeError("Exact-file leakage or conflicting labels found; inspect image_audit.json")
    id_sets = {name: {Path(p).stem for p, _ in d.samples} for name, d in datasets.items()}
    for n in SIZES:
        a, b, c = id_sets[f"train_{n}"], id_sets["validation"], id_sets["test"]
        if a & b or a & c or b & c:
            raise RuntimeError("Selected train, validation and test image IDs overlap")

    source_files = [p for folder in ("training", "models", "data", "evaluation", "inference")
                    for p in (ROOT / folder).glob("*.py")]
    source_hashes = {}
    for p in source_files:
        relative = p.relative_to(ROOT)
        target = OUT / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        source_hashes[str(relative)] = hashlib.sha256(p.read_bytes()).hexdigest()
    save("source_hashes.json", source_hashes)
    plan = {
        "created_at": now(), "status": "fixed before training and test scoring",
        "training_sizes": list(SIZES), "models": list(MODELS), "epochs": 10,
        "batch_size": 20, "evaluation_batch_size": 64, "seed": SEED,
        "image_size": 128, "learning_rate": 0.0003, "weight_decay": 0.0001,
        "num_workers": 2, "device": "mps", "optimizer": "AdamW",
        "initialization": "Each run starts from random weights; no continuation or pretraining",
        "checkpoint_selection": "highest validation balanced accuracy; earliest tie",
        "test_policy": "Same 1,232 test images; evaluate selected checkpoint once; no test tuning",
        "decision_rule": "argmax([not_cat, cat]); exact ties choose not_cat",
        "datasets": {name: dataset_summary(d) for name, d in datasets.items()},
        "manifest_sha256": hashes, "torch_version": torch.__version__,
        "platform": platform.platform(), "python": sys.version,
        "unique_selected_files_decoded": len(audit), "cross_split_exact_file_duplicates": 0,
        "within_split_exact_duplicate_groups": len(duplicates),
        "train_1000_10000_id_overlap": len(id_sets["train_1000"] & id_sets["train_10000"]),
        "subset_method": "Existing seeded per-class random.sample; selections at different sizes need not be nested",
        "full_run_image_uses": {str(n): n * 10 for n in SIZES},
        "full_run_optimizer_updates": {str(n): n // 20 * 10 for n in SIZES},
    }
    save("plan.json", plan)
    print(json.dumps({"preflight": "passed", "counts": {k: len(v) for k, v in datasets.items()},
                      "duplicate_groups": len(duplicates), "subset_overlap": plan["train_1000_10000_id_overlap"]}), flush=True)

    for n in SIZES:
        folders = {}
        for model in MODELS:
            # Recheck availability before each run so both models get the frozen list.
            current = build_dataset(data_root, "train", 128, n // 2, SEED)
            if manifest_digest(current) != hashes[f"train_{n}"]:
                raise RuntimeError("Training image availability changed after the plan")
            run = ROOT / "runs" / f"{model}_{n}_images_seed42_{DATE}"
            folders[model] = run
            run_command(f"{model}_{n}_train", [sys.executable, "-m", "training.train", "--model", model,
                "--train-per-class", str(n // 2), "--epochs", "10", "--batch-size", "20",
                "--image-size", "128", "--lr", "0.0003", "--weight-decay", "0.0001",
                "--seed", "42", "--device", "mps", "--num-workers", "2", "--output", str(run)])
            config = json.loads((run / "config.json").read_text())
            if config["train_manifest_sha256"] != hashes[f"train_{n}"] or config["validation_manifest_sha256"] != hashes["validation"]:
                raise RuntimeError("Recorded training/validation manifests differ from the plan")
        for model in MODELS:
            run = folders[model]
            run_command(f"{model}_{n}_test", [sys.executable, "-m", "evaluation.evaluate", str(run / "best.pt"),
                "--split", "test", "--device", "mps", "--batch-size", "64", "--output", str(run / "test")])
            metrics = json.loads((run / "test/metrics.json").read_text())
            if metrics["manifest_sha256"] != hashes["test"]:
                raise RuntimeError("Test images differ from the frozen plan")
        run_command(f"comparison_{n}", [sys.executable, "-m", "evaluation.compare", str(folders["cnn"]),
            str(folders["vit"]), "--output", str(OUT / f"comparison_{n}")])
    save("status.json", {"status": "training_and_test_complete", "completed_at": now(), "completed_stages": COMPLETED})
    print("All four training runs and test evaluations are complete.", flush=True)


COMPLETED = []
if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        save("status.json", {"status": "failed", "failed_at": now(), "error": repr(error), "completed_stages": COMPLETED})
        raise
