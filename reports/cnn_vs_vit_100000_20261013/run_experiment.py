"""Freeze 100,000 real images, train CNN and ViT, then evaluate both.

The earlier 100/1,000/10,000 runs are preserved. This experiment adds a larger
size with fresh random weights, the same training recipe, and unchanged held-out
validation/test photographs. Download preparation must finish before launching.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from data.cat_data import CatDataset, build_dataset, dataset_summary, select_manifest
from training.train import write_manifest

COMPLETED = []


def now():
    return datetime.now(ZoneInfo("America/New_York")).isoformat()


def save(name, value):
    path = OUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def audit_image(item):
    path, target, split = item
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.convert("RGB").load()
    return dict(path=path, target=target, split=split, sha256=digest)


def command(stage, arguments):
    save("status.json", dict(status="running", stage=stage, updated_at=now(), completed_stages=COMPLETED))
    started = time.monotonic()
    print(f"START {stage}", flush=True)
    with (OUT / f"{stage}.log").open("x") as log:
        process = subprocess.Popen(arguments, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in process.stdout:
            log.write(line)
            log.flush()
            if stage.endswith("train"):
                print(line, end="", flush=True)
        code = process.wait()
    if code:
        raise RuntimeError(f"{stage} exited with {code}; inspect its log")
    COMPLETED.append(dict(stage=stage, seconds=time.monotonic() - started,
                          completed_at=now(), command=arguments))
    save("completed_stages.json", COMPLETED)
    print(f"DONE {stage}: {COMPLETED[-1]['seconds']:.1f} seconds", flush=True)


def main():
    if (OUT / "plan.json").exists():
        raise RuntimeError("A frozen plan already exists; do not overwrite prior evidence")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; refusing silent CPU fallback")
    datasets = {s: build_dataset(ROOT / "data/assets", s) for s in ("train", "validation", "test")}
    save("dataset_availability.json", dict(audited_at=now(),
         splits={s: dataset_summary(d) for s, d in datasets.items()},
         note="Counts of downloaded manifest-listed images, before experiment selection"))
    if len(datasets["train"]) < 100000:
        raise RuntimeError("Fewer than 100,000 downloaded training images")
    items = [(p, target, split) for split, data in datasets.items() for p, target in data.samples]
    print(f"Auditing {len(items):,} actual image files before selection", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        audit = list(pool.map(audit_image, items))
    by_hash = defaultdict(list)
    for row in audit:
        by_hash[row["sha256"]].append(row)
    groups = [rows for rows in by_hash.values() if len(rows) > 1]
    excluded = set()
    for rows in groups:
        training = [r for r in rows if r["split"] == "train"]
        evaluation = [r for r in rows if r["split"] != "train"]
        if evaluation or len({r["target"] for r in rows}) > 1:
            # Held-out images remain untouched. Exclude their training copies,
            # and exclude training files with contradictory duplicate labels.
            excluded.update(r["path"] for r in training)
        else:
            excluded.update(r["path"] for r in training[1:])
    save("image_audit.json", dict(decoded_images=len(audit), files=audit,
                                  duplicate_groups=groups, excluded_training_paths=sorted(excluded)))
    full = datasets["train"]
    pools = {target: [p for p, t in full.samples if t == target and p not in excluded] for target in (0, 1)}
    cats = min(50000, len(pools[1]))
    counts = {1: cats, 0: 100000 - cats}
    if any(len(pools[t]) < counts[t] for t in counts):
        raise RuntimeError(f"Need more unique photographs after duplicate filtering: {counts}")
    samples = []
    for target, label in ((0, "not_cat"), (1, "cat")):
        chosen = sorted(random.Random(f"42:train:{label}").sample(pools[target], counts[target]))
        samples.extend((p, target) for p in chosen)
    selected = CatDataset(samples, full.transform, full.split, full.data_root,
                          full.available_counts, full.missing_counts, full.ignored_count)
    datasets["train"] = selected
    selected_paths = {p for p, _ in samples}
    selected_hashes = [r["sha256"] for r in audit if r["path"] in selected_paths]
    if len(selected_hashes) != 100000 or len(set(selected_hashes)) != 100000:
        raise RuntimeError("The frozen training selection is not 100,000 distinct files")
    hashes = {s: write_manifest(d, OUT / f"{s}_manifest.csv") for s, d in datasets.items()}
    old = ROOT / "runs/cnn_100_images_seed42_20261007"
    for split, path in (("validation", old / "validation_manifest.csv"), ("test", old / "test/manifest.csv")):
        if hashes[split] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError(f"{split} differs from the original experiment")
    id_sets = {s: {Path(p).stem for p, _ in d.samples} for s, d in datasets.items()}
    if id_sets["train"] & (id_sets["validation"] | id_sets["test"]) or id_sets["validation"] & id_sets["test"]:
        raise RuntimeError("Image ID leakage between splits")
    source_hashes = {}
    for folder in ("data", "training", "evaluation", "models", "inference"):
        for source in (ROOT / folder).glob("*.py"):
            relative = source.relative_to(ROOT)
            target = OUT / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            source_hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    save("source_hashes.json", source_hashes)
    plan = dict(created_at=now(), training_sizes=[100000], models=["cnn", "vit"],
        epochs=10, batch_size=20, image_size=128, seed=42, optimizer="AdamW",
        learning_rate=0.0003, weight_decay=0.0001, device="mps", num_workers=2,
        initialization="fresh random weights for each architecture; no pretrained weights",
        checkpoint_selection="highest validation balanced accuracy; earliest tie",
        datasets={s: dataset_summary(d) for s, d in datasets.items()}, manifest_sha256=hashes,
        unique_training_images=100000, image_uses_per_model=1000000, optimizer_updates_per_model=50000,
        one_million_unique_images_available=False,
        verified_training_label_ids=482782,
        class_balance_note="Use up to 50,000 available distinct cats; fill the remainder with verified non-cats",
        test_policy="Same 1,232 test images; score only the validation-selected checkpoint; no test tuning",
        duplicate_policy="Exclude exact byte duplicates, train/evaluation copies, and contradictory duplicate labels",
        exclusions=len(excluded), torch_version=str(torch.__version__),
        subset_method="Seeded per-class selection frozen in a checked CSV; subsets across sizes need not be nested")
    save("plan.json", plan)
    print(json.dumps({"preflight": "passed", "counts": counts, "excluded": len(excluded)}), flush=True)

    folders = {}
    for model in ("cnn", "vit"):
        run = ROOT / "runs" / f"{model}_100000_images_seed42_20261013"
        folders[model] = run
        command(f"{model}_100000_train", [sys.executable, "-m", "training.train", "--model", model,
            "--train-manifest", str(OUT / "train_manifest.csv"), "--epochs", "10", "--batch-size", "20",
            "--image-size", "128", "--lr", "0.0003", "--weight-decay", "0.0001", "--seed", "42",
            "--device", "mps", "--num-workers", "2", "--output", str(run)])
        config = json.loads((run / "config.json").read_text())
        if config["train_manifest_sha256"] != hashes["train"] or config["validation_manifest_sha256"] != hashes["validation"]:
            raise RuntimeError("Training or validation differed from the frozen plan")
    for model, run in folders.items():
        command(f"{model}_100000_test", [sys.executable, "-m", "evaluation.evaluate", str(run / "best.pt"),
            "--split", "test", "--batch-size", "64", "--device", "mps", "--output", str(run / "test")])
        result = json.loads((run / "test/metrics.json").read_text())
        if result["manifest_sha256"] != hashes["test"]:
            raise RuntimeError("Test differed from the frozen plan")
    command("comparison_100000", [sys.executable, "-m", "evaluation.compare", str(folders["cnn"]),
            str(folders["vit"]), "--output", str(OUT / "comparison_100000")])
    save("status.json", dict(status="training_and_test_complete", completed_at=now(), completed_stages=COMPLETED))
    print("Both 100,000-image models have completed training and testing.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        save("status.json", dict(status="failed", error=repr(error), updated_at=now(), completed_stages=COMPLETED))
        raise
