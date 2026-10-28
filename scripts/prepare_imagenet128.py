"""Audit all pinned images, deduplicate exact RGB identities and propose indices.

Image grids remain in the ignored local dataset directory, never in Git.
Full experiment approval is deliberately false in the generated protocol.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from data.imagenet128 import CAT_CLASSES, SIZES, prepare_cache, unique_candidates, freeze_indices
from data.imagenet128_source import DEFAULT_DATA, DATASET, REVISION, sha256


def main():
    folder, cache = DEFAULT_DATA, DEFAULT_DATA / "cache"
    audit = prepare_cache(folder)
    train_labels = np.load(cache / "train-labels.npy", mmap_mode="r", allow_pickle=False)
    test_labels = np.load(cache / "validation-labels.npy", mmap_mode="r", allow_pickle=False)
    train_hashes = np.load(cache / "train-pixel-sha256.npy", mmap_mode="r", allow_pickle=False)
    test_hashes = np.load(cache / "validation-pixel-sha256.npy", mmap_mode="r", allow_pickle=False)
    train, train_audit = unique_candidates(train_labels, train_hashes, test_hashes)
    test, test_audit = unique_candidates(test_labels, test_hashes)
    identity = {"revision": REVISION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "train": train_audit, "official_validation": test_audit,
                "eligible_train_cat_counts": {str(i): int((train_labels[train] == i).sum()) for i in CAT_CLASSES},
                "eligible_test_cat_counts": {str(i): int((test_labels[test] == i).sum()) for i in CAT_CLASSES},
                "scope": "Exact decoded RGB identity only; near duplicates are not detected. Training excludes every official-validation pixel hash."}
    (cache / "identity-audit.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(identity, indent=2), flush=True)
    # Preserve official test rows; report their exact duplicate correlation.
    indices = freeze_indices(train_labels, train, test_labels, np.arange(len(test_labels)))
    destination = cache / "frozen-indices.npz"
    np.savez_compressed(destination, **indices)
    protocol = {
        "approved_for_full_training": False, "approved_train_sizes": [], "dataset": DATASET, "revision": REVISION,
        "seed": 42, "sizes": list(SIZES), "models": ["cnn", "vit"], "input_size": 128,
        "cat_classes": list(CAT_CLASSES), "label_scope": "Five domestic-cat primary classes vs other primary classes; not verified cat absence",
        "source_preprocessing": audit["source_preprocessing"],
        "cache_audit_sha256": sha256(cache / "cache-audit.json"),
        "identity_audit_sha256": sha256(cache / "identity-audit.json"),
        "indices_sha256": sha256(destination),
        "batch_size": 256, "epochs": 10, "minimum_optimizer_steps": 500,
        "lr": 0.0003, "weight_decay": 0.0001, "optimizer": "AdamW", "gradient_clip_norm": 1.0,
        "precision": "bf16", "workers": 4, "persistent_workers": True,
        "loss": "mean of per-example cross entropy times fixed N/(2*class_count); no per-batch weight renormalization",
        "augmentation": "GPU horizontal flip p=.5; brightness/contrast/saturation factors U(.9,1.1), batch-shared random operation order; fixed independent augmentation generator",
        "checkpoint_selection": "Ten predeclared ceil(k*epochs/10) balanced-validation looks; earliest tie. Extra epoch10 diagnostic is excluded unless already a milestone.",
        "validation": "200 unique training cats per breed plus 1000 training non-cats, reserved first",
        "test": "Official 50000 validation rows retained, including reported duplicate correlation; headline all 250 cat rows plus 250 seeded negative rows; unlabeled test ignored",
        "schedule_note": "Candidate only. Root must confirm batch/lr/epochs and any full-epoch 500-step floor before training.",
        "counts": {},
    }
    for size in SIZES:
        selected = indices[f"train_{size}"]
        labels = train_labels[selected]
        if len(np.unique(selected)) != size or np.intersect1d(selected, indices["validation"]).size:
            raise RuntimeError("Frozen subset identity or validation exclusion failed")
        protocol["counts"][str(size)] = {"unique_images": size, "cat": int(np.isin(labels, CAT_CLASSES).sum()),
                                          "not_cat": int((~np.isin(labels, CAT_CLASSES)).sum()),
                                          "by_cat_class": {str(i): int((labels == i).sum()) for i in CAT_CLASSES}}
    for small, large in zip(SIZES, SIZES[1:]):
        if not np.isin(indices[f"train_{small}"], indices[f"train_{large}"]).all():
            raise RuntimeError("Training subsets are not nested")
    (cache / "proposed-protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8", newline="\n")
    # A scientific source/sample audit, rendered directly from the cache pixels.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    images = np.load(cache / "train-images.npy", mmap_mode="r", allow_pickle=False)
    examples = [int(train[train_labels[train] == i][0]) for i in CAT_CLASSES]
    negatives = train[~np.isin(train_labels[train], CAT_CLASSES)]
    examples.extend(np.random.default_rng(42).choice(negatives, 5, replace=False).tolist())
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))
    for axis, row in zip(axes.flat, examples):
        axis.imshow(images[row].transpose(1, 2, 0)); axis.set_title(f"row {row}; class {int(train_labels[row])}", fontsize=9); axis.axis("off")
    figure.suptitle("Pinned released 128px pixels; labels are primary classes")
    figure.tight_layout(); figure.savefig(folder / "sample-grid.png", dpi=160); plt.close(figure)
    (cache / "sample-grid-rows.json").write_text(json.dumps(examples) + "\n", encoding="utf-8")
    print("Proposed protocol and local-only sample grid saved; experiment approval remains false.", flush=True)


if __name__ == "__main__":
    main()
