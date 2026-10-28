"""Prepare full-scene data and freeze a recipe before any new test inference."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq

from data.imagenet_fullframe import prepare_cache
from data.imagenet_fullframe_source import DEFAULT_DATA, DATASET, REVISION
from data.imagenet128 import CAT_CLASSES, SIZES, freeze_indices, unique_candidates
from data.imagenet128_source import sha256
from data.full_frame import full_frame_spec
from models.execution import EXACT_GELU


def legacy_identity_comparison(cache, legacy=Path("data/external/imagenet128")):
    results = {}
    for split in ("train", "validation"):
        current_ids = np.load(cache / f"{split}-source-identities.npy", mmap_mode="r", allow_pickle=False)
        current_labels = np.load(cache / f"{split}-labels.npy", mmap_mode="r", allow_pickle=False)
        offset, mismatches = 0, 0
        for source in sorted((legacy / "data").glob(f"{split}-*.parquet")):
            for batch in pq.ParquetFile(source).iter_batches(batch_size=1024, columns=["image.path", "label"]):
                paths = np.array([row["image"]["path"].encode("ascii") for row in batch.to_pylist()], dtype="S128")
                labels = batch.column("label").to_numpy(zero_copy_only=False)
                stop = offset + len(batch)
                mismatches += int((paths != current_ids[offset:stop]).sum())
                mismatches += int((labels != current_labels[offset:stop]).sum())
                offset = stop
        if offset != len(current_ids):
            raise ValueError("Legacy image identity count differs from original source")
        results[split] = {"rows_compared": offset, "identity_or_label_mismatches": mismatches,
                          "all_rows_same_image_identity_order": mismatches == 0}
    return results


def freeze(folder=DEFAULT_DATA):
    cache = folder / "cache"
    audit = prepare_cache(folder)
    source_id_audit = {}
    source_identities = {}
    for split in ("train", "validation"):
        source_identities[split] = np.load(cache / f"{split}-source-identities.npy", mmap_mode="r", allow_pickle=False)
        ids = source_identities[split]
        if len(np.unique(ids)) != len(ids) or (ids == b"").any():
            raise ValueError("Original split filenames are empty or repeated")
        source_id_audit[split] = {"rows": len(ids), "unique_nonempty_filenames": len(ids)}
    overlap = np.intersect1d(source_identities["train"], source_identities["validation"])
    if len(overlap):
        raise ValueError("Original filename identity occurs in train and held-out split")
    source_id_audit["cross_split_filename_overlap"] = 0
    labels = np.load(cache / "train-labels.npy", mmap_mode="r", allow_pickle=False)
    test_labels = np.load(cache / "validation-labels.npy", mmap_mode="r", allow_pickle=False)
    hashes = np.load(cache / "train-pixel-sha256.npy", mmap_mode="r", allow_pickle=False)
    test_hashes = np.load(cache / "validation-pixel-sha256.npy", mmap_mode="r", allow_pickle=False)
    train, train_audit = unique_candidates(labels, hashes, test_hashes)
    test, test_audit = unique_candidates(test_labels, test_hashes)
    comparison = legacy_identity_comparison(cache)
    previous = Path("data/external/imagenet128/cache/frozen-indices.npz")
    old = np.load(previous, allow_pickle=False)
    can_reuse = all(r["all_rows_same_image_identity_order"] for r in comparison.values())
    eligible = np.zeros(len(labels), dtype=bool); eligible[train] = True
    for key in ("train_1000", "train_10000", "train_100000", "train_1000000", "validation"):
        can_reuse = can_reuse and bool(eligible[old[key]].all())
    indices = ({key: old[key].copy() for key in old.files} if can_reuse else
               freeze_indices(labels, train, test_labels, np.arange(len(test_labels))))
    identity = {"dataset": DATASET, "revision": REVISION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "train": train_audit, "official_validation": test_audit, "legacy_identity_comparison": comparison,
                "source_filename_identity_audit": source_id_audit,
                "reused_exact_previous_image_membership": can_reuse,
                "membership_scope": "Exact prior photo identities retained if source names/order/labels and all new pixel-uniqueness/disjointness checks permit; otherwise newly frozen nested sets, explicitly reported.",
                "eligible_train_cat_counts": {str(i): int((labels[train] == i).sum()) for i in CAT_CLASSES},
                "near_duplicate_detection": False}
    (cache / "identity-audit.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8", newline="\n")
    destination = cache / "frozen-indices.npz"
    if can_reuse:
        shutil.copyfile(previous, destination)
    else:
        np.savez_compressed(destination, **indices)
    recipe = json.loads(Path("reports/imagenet128_scale_20261028/approved-protocol.json").read_text())
    for obsolete in ("schedule_note", "approval_note"):
        recipe.pop(obsolete, None)
    recipe.update({"approved_for_full_training": False, "approved_train_sizes": [],
                   "dataset": DATASET, "revision": REVISION, "input_preprocessing": "letterbox",
                   "preprocessing_spec": full_frame_spec(), "execution_semantics": EXACT_GELU,
                   "source_preprocessing": audit["source_preprocessing"],
                   "cache_audit_sha256": sha256(cache / "cache-audit.json"),
                   "identity_audit_sha256": sha256(cache / "identity-audit.json"),
                   "indices_sha256": sha256(destination),
                   "counts": {}, "paired_photo_membership_with_cropped_baseline": can_reuse,
                   "approval_basis": "User requested uncropped million-image rerun on Windows CUDA. Full-data and CUDA numerical checks must pass before launch; no test scores may guide settings."})
    for size in SIZES:
        selected = indices[f"train_{size}"]
        keys = np.asarray(hashes[selected]).view("V32").reshape(-1)
        val_keys = np.asarray(hashes[indices["validation"]]).view("V32").reshape(-1)
        test_keys = np.asarray(test_hashes).view("V32").reshape(-1)
        if len(selected) != size or len(np.unique(keys)) != size or np.intersect1d(keys, val_keys).size or np.intersect1d(keys, test_keys).size:
            raise ValueError("Full-frame unique training or held-out pixel separation failed")
        targets = labels[selected]
        recipe["counts"][str(size)] = {"unique_images": size, "cat": int(np.isin(targets, CAT_CLASSES).sum()),
                                      "not_cat": int((~np.isin(targets, CAT_CLASSES)).sum()),
                                      "by_cat_class": {str(i): int((targets == i).sum()) for i in CAT_CLASSES}}
        if recipe["counts"][str(size)]["cat"] != size // 200 or any(v != size // 1000 for v in recipe["counts"][str(size)]["by_cat_class"].values()):
            raise ValueError("Full-frame binary/breed counts differ from the frozen recipe")
    if len(np.unique(hashes[indices["validation"]], axis=0)) != 2000:
        raise ValueError("Validation contains duplicate full-frame inputs")
    if len(np.unique(test_hashes[indices["balanced_test"]], axis=0)) != 500:
        raise ValueError("Balanced test has duplicate full-frame inputs")
    for small, large in zip(SIZES, SIZES[1:]):
        if not np.isin(indices[f"train_{small}"], indices[f"train_{large}"]).all():
            raise ValueError("Full-frame training pools are not nested")
    (cache / "proposed-protocol.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"data_ready": True, "reused_prior_photo_membership": can_reuse, "counts": recipe["counts"]}), flush=True)


if __name__ == "__main__":
    freeze()
