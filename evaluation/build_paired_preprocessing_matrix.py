"""Produce paired crop/full-frame controls after all sixteen saved runs finish.

Run on the assigned Windows RTX 5070 Ti. This command only reuses the four
selected million-image checkpoints; it never trains or selects a new model.
Progress has its own schema. A final matrix is published only after postflight.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import torch

from data.imagenet128 import CachedImages
from data.imagenet128_source import verify as verify_source
from data.imagenet_fullframe_source import DEFAULT_DATA as DEFAULT_FULL_DATA
from evaluation import replay_imagenet_scale_results as producer
from evaluation import verify_imagenet_scale_results as strict
from evaluation.benchmark_fullframe_gpu import close_loader
from evaluation.imagenet_explain import load_predictions
from evaluation.verify_cross_domain_results import EXPECTED_CELLS, verify_matrix
from models.execution import checkpoint_execution
from training.imagenet_scale import evaluate, keep_windows_awake, make_loader
from training.train import load_checkpoint

DOMAINS = ("crop", "full_frame")
SOURCE_PINS = {"crop": (strict.DATASET, strict.REVISION), "full_frame": (strict.FULL_DATASET, strict.FULL_REVISION)}
SOURCE_LAYOUT = {"crop": {"train": 13, "validation": 1}, "full_frame": {"train": 310, "validation": 14}}
RUN_ARTIFACTS = ("config.json", "history.jsonl", "result.json", "best.pt", "last.pt", "test-predictions.csv")
LIMITATIONS = [
    "One seed (42); no new training, threshold selection, calibration or checkpoint selection.",
    "Crop/full-frame inputs change object scale, framing, padding and interpolation; these controls do not isolate cropping alone.",
    "Historical native-GELU/MHA-fastpath execution and corrected canonical execution differ and are recorded per pass.",
    "Scores are uncalibrated softmax values. The fixed decision rule is raw-logit argmax.",
    "Five domestic-cat primary classes versus other primary classes; negatives are not verified absence of incidental cats.",
    "The official test rows are reused for fixed controls; this certificate does not approve final quality claims or slides.",
]


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_npy(path, value):
    path = Path(path)
    strict.require(not path.exists(), "Preserve an existing derived identity array")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def reference(base, path):
    path = Path(path).resolve()
    return {"path": Path(os.path.relpath(path, Path(base).resolve())).as_posix(), "sha256": strict.sha256(path)}


def source_inventory(data, domain, *, layout=None):
    """Validate the complete pinned tree/receipts without reading image payloads."""
    data = Path(data).resolve()
    layout = SOURCE_LAYOUT[domain] if layout is None else layout
    tree_path, provenance_path = data / "source-tree.json", data / "download-provenance.json"
    tree_hash, provenance_hash = strict.sha256(tree_path), strict.sha256(provenance_path)
    tree, provenance = strict.read_json(tree_path), strict.read_json(provenance_path)
    dataset, revision = SOURCE_PINS[domain]
    strict.require((provenance.get("dataset"), provenance.get("revision")) == (dataset, revision)
                   and bool(provenance.get("completed_at_utc")), "Complete pinned download provenance is required")
    expected = {"README.md", "LICENSE"}
    for split, count in layout.items():
        expected.update(f"data/{split}-{i:05d}-of-{count:05d}.parquet" for i in range(count))
    strict.require(isinstance(tree, list) and all(isinstance(e, dict) and isinstance(e.get("path"), str) for e in tree),
                   "Invalid source tree")
    strict.require(len(tree) == len(expected) and {e["path"] for e in tree} == expected,
                   "Source tree does not cover the exact pinned file layout")
    entries = {entry["path"]: entry for entry in tree}
    receipts = provenance.get("files")
    strict.require(isinstance(receipts, list) and all(isinstance(r, dict) and isinstance(r.get("path"), str) for r in receipts),
                   "Invalid verified receipt inventory")
    strict.require(len(receipts) == len(expected) and {r["path"] for r in receipts} == expected,
                   "Completed provenance must cover every exact source-tree file once")
    for record in receipts:
        entry = entries[record["path"]]
        lfs = entry.get("lfs", {}).get("oid")
        strict.require(entry.get("type") == "file" and type(entry.get("size")) is int and entry["size"] >= 0,
                       "Invalid source tree file record")
        strict.require(isinstance(entry.get("oid"), str) and len(entry["oid"]) == 40
                       and all(c in "0123456789abcdef" for c in entry["oid"]), "Source tree Git blob identity is missing")
        strict.require(record.get("verified") is True and type(record.get("bytes")) is int
                       and record["bytes"] == entry["size"] and strict.is_sha256(record.get("sha256"))
                       and record.get("source_git_blob") == entry.get("oid")
                       and record.get("source_lfs_sha256") == lfs
                       and (lfs is None or record["sha256"] == lfs), "Verified source receipt differs from pinned tree")
        if entry["path"].endswith(".parquet"):
            strict.require(strict.is_sha256(lfs) and entry.get("lfs", {}).get("size") == entry["size"],
                           "Parquet source requires a pinned LFS digest and size")
    strict.require(strict.sha256(tree_path) == tree_hash and strict.sha256(provenance_path) == provenance_hash,
                   "Source metadata changed during inventory")
    validation = sorted((e for e in tree if e["path"].startswith("data/validation-")), key=lambda e: e["path"])
    return {"entries": validation, "source_tree_sha256": tree_hash, "download_provenance_sha256": provenance_hash}


def audited_cache_path(data, audit, name):
    data = Path(data).resolve()
    path = data / "cache" / name
    records = [r for r in audit["splits"]["validation"]["cache_files"] if r.get("path", "").replace("\\", "/") == f"cache/{name}"]
    strict.require(len(records) == 1, "Actual canonical validation cache file must be audited")
    strict.verify_cache_record(data, "validation", records[0])
    return path


def ascii_identities(values, rows):
    values = np.asarray(values)
    strict.require(values.shape == (rows,) and values.dtype.kind in "SU", "Source IDs require one string per row")
    encoded = []
    for value in values:
        try:
            identity = bytes(value).decode("ascii") if values.dtype.kind == "S" else str(value)
            raw = identity.encode("ascii")
        except (UnicodeError, TypeError) as error:
            raise ValueError("Source identities must be ASCII") from error
        strict.require(bool(identity.strip()) and 0 < len(raw) <= 128 and "\0" not in identity,
                       "Source identity must be nonempty ASCII of at most128 bytes")
        encoded.append(raw)
    identities = np.asarray(encoded, dtype="S128")
    strict.require(len(np.unique(identities)) == rows, "Duplicate source filename identity")
    return identities


def audited_validation_shards(split, entries, expected_rows):
    """Anchor mutable local source metadata to the approved cache's raw inputs."""
    shards = split.get("shards")
    strict.require(isinstance(shards, list) and len(shards) == len(entries),
                   "Cache-audit validation shard coverage differs from raw source")
    offset = 0
    for entry, shard in zip(entries, shards):
        strict.require(isinstance(shard, dict) and shard.get("path") == entry["path"]
                       and strict.is_sha256(shard.get("sha256")) and shard["sha256"] == entry["lfs"]["oid"],
                       "Raw validation path/SHA differs from approved cache-audit shard")
        strict.require(type(shard.get("rows")) is int and shard["rows"] > 0
                       and type(shard.get("global_start")) is int and shard["global_start"] == offset,
                       "Cache-audit validation shard rows/contiguous offset differ")
        offset += shard["rows"]
        strict.require(offset <= expected_rows, "Cache-audit validation shard rows exceed expected total")
    strict.require(offset == expected_rows, "Cache-audit validation shard rows do not cover expected total")
    return shards


def derive_source_identities(data, domain, output, *, expected_rows=50000, layout=None):
    """Read only image.path/label from independently verified validation shards.

    expected_rows/layout are injectable solely for tiny CPU unit fixtures. CLI
    calls use the actual 50,000-row,16/326-file pinned layouts.
    """
    data, output = Path(data).resolve(), Path(output).resolve()
    inventory = source_inventory(data, domain, layout=layout)
    audit_path = data / "cache/cache-audit.json"
    audit_hash = strict.sha256(audit_path)
    audit = strict.read_json(audit_path)
    strict.require((audit.get("dataset"), audit.get("revision")) == SOURCE_PINS[domain], "Identity source/cache pin differs")
    if domain == "full_frame":
        strict.require(audit.get("source_tree_sha256") == inventory["source_tree_sha256"],
                       "Full-frame raw source tree differs from the actual cache audit")
    split = audit["splits"]["validation"]
    strict.require(split.get("rows") == expected_rows and split.get("all_images_decoded") is True, "Identity cache decode audit incomplete")
    # Validate the entire ledger before opening any raw Parquet. In particular,
    # replacing cropped source files plus their local tree/provenance cannot
    # substitute new filenames under an unchanged approved pixel/label audit.
    approved_shards = audited_validation_shards(split, inventory["entries"], expected_rows)
    image_path = audited_cache_path(data, audit, "validation-images.npy")
    label_path = audited_cache_path(data, audit, "validation-labels.npy")
    strict.verify_image_array(image_path, expected_rows)
    cache_labels = np.load(label_path, allow_pickle=False)
    strict.require(cache_labels.shape == (expected_rows,) and cache_labels.dtype.kind in "iu"
                   and ((cache_labels >= 0) & (cache_labels < 1000)).all(), "Invalid audited source labels")
    identities, source_labels, shards = [], [], []
    offset = 0
    for entry, approved in zip(inventory["entries"], approved_shards):
        path = data / entry["path"]
        strict.require(verify_source(path, entry), "Pinned validation Parquet checksum mismatch")
        begin = offset
        strict.require(begin == approved["global_start"], "Raw validation offset differs from approved cache-audit shard")
        parquet = pq.ParquetFile(path)
        try:
            count = parquet.metadata.num_rows
            strict.require(count == approved["rows"], "Raw validation metadata rows differ from approved cache-audit shard")
            strict.require(count > 0 and offset + count <= expected_rows, "Source identity metadata exceeds expected row count")
            for batch in parquet.iter_batches(batch_size=1024, columns=["image.path", "label"], use_threads=False):
                labels = batch.column("label").to_numpy(zero_copy_only=False)
                strict.require(not batch.column("label").null_count and labels.dtype.kind in "iu"
                               and ((labels >= 0) & (labels < 1000)).all(), "Invalid raw source labels")
                for item in batch.to_pylist():
                    identity = item["image"]["path"]
                    strict.require(isinstance(identity, str), "Missing raw source filename identity")
                    identities.append(identity)
                source_labels.extend(labels.tolist())
                offset += len(batch)
                strict.require(offset <= expected_rows and offset - begin <= count, "Decoded source identity count exceeds metadata")
            strict.require(offset - begin == count, "Source identity decoded count differs from metadata")
        finally:
            parquet.close()
        shard_ref = reference(output, path)
        strict.require(shard_ref["sha256"] == entry["lfs"]["oid"], "Pinned source changed while deriving identities")
        shards.append({"path": shard_ref["path"], "sha256": entry["lfs"]["oid"], "bytes": entry["size"],
                       "global_start": begin, "rows": count, "independently_verified_lfs_sha256": True,
                       "cache_audit_shard_join": {key: approved[key] for key in ("path", "sha256", "rows", "global_start")},
                       "columns_read": ["image.path", "label"]})
    strict.require(offset == expected_rows, "Source identity rows do not equal expected total")
    ids = ascii_identities(np.asarray(identities), expected_rows)
    labels = np.asarray(source_labels, dtype=np.int64)
    strict.require(np.array_equal(labels, cache_labels), "Raw source labels/order differ from actual cache labels")
    if domain == "full_frame":
        ids_path = audited_cache_path(data, audit, "validation-source-identities.npy")
        existing = ascii_identities(np.load(ids_path, allow_pickle=False), expected_rows)
        strict.require(np.array_equal(ids, existing), "Derived full-frame source IDs/order differ from audited cache")
    else:
        ids_path = output / "crop-source-identities.npy"
        atomic_npy(ids_path, ids)
    strict.require(strict.sha256(data / "source-tree.json") == inventory["source_tree_sha256"]
                   and strict.sha256(data / "download-provenance.json") == inventory["download_provenance_sha256"]
                   and strict.sha256(audit_path) == audit_hash, "Source metadata/cache audit changed during ID derivation")
    receipt = {"dataset": SOURCE_PINS[domain][0], "revision": SOURCE_PINS[domain][1], "split": "validation",
               "rows": expected_rows, "cache_audit_sha256": audit_hash, "source_ids_sha256": strict.sha256(ids_path),
               "source_labels_sha256": strict.sha256(label_path), "all_rows_verified": True,
               "method": "exact filenames/labels from pinned source", "shards": shards,
               "source_tree": reference(output, data / "source-tree.json"),
               "download_provenance": reference(output, data / "download-provenance.json"),
               "source_tree_sha256": inventory["source_tree_sha256"],
               "download_provenance_sha256": inventory["download_provenance_sha256"]}
    receipt_path = output / f"{domain}-source-identity-receipt.json"
    strict.require(not receipt_path.exists(), "Preserve an existing source identity receipt")
    atomic_json(receipt_path, receipt)
    item = {"cache_audit": reference(output, audit_path), "images": reference(output, image_path),
            "labels": reference(output, label_path), "source_ids": reference(output, ids_path),
            "source_identity_receipt": reference(output, receipt_path)}
    return {"item": item, "ids": ids, "labels": labels}


def require_paired_sources(crop, full):
    strict.require(np.array_equal(crop["ids"], full["ids"]) and np.array_equal(crop["labels"], full["labels"]),
                   "Crop/full-frame source filenames, order and labels must all match")


def selected_checkpoint_join(manifest, certificates):
    joins = []
    strict.require(set(manifest["checkpoints"]) == {f"{m}:{d}" for m in strict.MODELS for d in DOMAINS},
                   "Exactly four selected matrix checkpoints are required")
    for domain in DOMAINS:
        certificate = certificates[domain]
        strict.require(certificate.get("passed") is True and certificate.get("complete") is True
                       and certificate.get("completed_runs_verified") == 8, "Both strict eight-run certificates must be final")
        records = {}
        for record in certificate["runs"].values():
            pair = (record.get("model"), record.get("training_images"))
            strict.require(pair in strict.EXPECTED_PAIRS and pair not in records, "Invalid selection-certificate run inventory")
            records[pair] = record
        strict.require(set(records) == strict.EXPECTED_PAIRS, "Selection certificate omits an eight-run identity")
        for model in strict.MODELS:
            chosen, entry = records[model, 1000000], manifest["checkpoints"][f"{model}:{domain}"]
            digest = chosen.get("checkpoint_sha256")
            protocol_hash = chosen.get("protocol_sha256")
            strict.require(strict.is_sha256(digest) and entry["checkpoint"]["sha256"] == digest,
                           "Matrix checkpoint SHA must equal the strict selected million-image checkpoint")
            strict.require(strict.is_sha256(protocol_hash) and protocol_hash == certificate["protocol_sha256"]
                           and entry["protocol"]["sha256"] == protocol_hash, "Matrix selected protocol SHA differs")
            for cell in manifest.get("cells", []):
                if cell["model"] == model and cell["trained_on"] == domain:
                    strict.require(cell["checkpoint_sha256"] == digest and cell["protocol_sha256"] == protocol_hash,
                                   "Matrix cell substituted the common selected checkpoint")
            joins.append({"model": model, "trained_on": domain, "training_images": 1000000,
                          "checkpoint_sha256": digest, "protocol_sha256": protocol_hash,
                          "selected_epoch": chosen["selected_epoch"], "identical_selected_checkpoint": True})
    return joins


def run_artifact_snapshot(folders):
    return {str((folder / name).resolve()): strict.sha256(folder / name)
            for inventory in folders.values() for folder in inventory.values() for name in RUN_ARTIFACTS}


def executable_snapshot():
    names = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]).decode().split("\0")
    selected = {name for name in names if name and (Path(name).suffix.lower() in (".py", ".ps1", ".sh")
                or Path(name).name.startswith("requirements") or name == ".gitattributes")}
    strict.require(Path(__file__).relative_to(ROOT).as_posix() in selected, "Generator source is missing from the executable inventory")
    return {name: strict.sha256(ROOT / name) for name in sorted(selected)}


def input_snapshot(data, protocols, full_replays):
    paths = {Path(full_replays).resolve(), *(Path(p).resolve() for p in protocols.values())}
    for domain, folder in data.items():
        folder = Path(folder).resolve()
        paths.update(folder / name for name in ("source-tree.json", "download-provenance.json", "cache/cache-audit.json",
                                                "cache/identity-audit.json", "cache/frozen-indices.npz",
                                                "cache/validation-images.npy", "cache/validation-labels.npy"))
        if domain == "full_frame":
            paths.add(folder / "cache/validation-source-identities.npy")
        paths.update(folder / entry["path"] for entry in source_inventory(folder, domain)["entries"])
    return {str(path): strict.sha256(path) for path in sorted(paths)}


@contextmanager
def fixed_evaluation_policy():
    previous = (torch.backends.mha.get_fastpath_enabled(), torch.backends.cuda.matmul.fp32_precision,
                torch.backends.cudnn.conv.fp32_precision, torch.backends.cudnn.benchmark)
    torch.backends.mha.set_fastpath_enabled(True)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.backends.mha.set_fastpath_enabled(previous[0])
        torch.backends.cuda.matmul.fp32_precision = previous[1]
        torch.backends.cudnn.conv.fp32_precision = previous[2]
        torch.backends.cudnn.benchmark = previous[3]


def actual_pass(model, checkpoint, loader, name):
    """The producer hook runs before the shared evaluator can score any logits."""
    with checkpoint_execution(checkpoint), torch.autocast("cuda", enabled=False), producer.replay_logit_guard(model) as guard:
        policy = {"mha_fastpath_enabled": torch.backends.mha.get_fastpath_enabled(),
                  "cuda_matmul_fp32_precision": torch.backends.cuda.matmul.fp32_precision,
                  "cudnn_conv_fp32_precision": torch.backends.cudnn.conv.fp32_precision,
                  "cudnn_benchmark": torch.backends.cudnn.benchmark, "precision": "float32", "batch_size": 256}
        metrics, live = evaluate(model, loader, torch.device("cuda"), channels_last=name == "cnn")
    return metrics, live, dict(guard), policy


def write_predictions(path, ids, labels, live):
    targets = np.isin(labels, strict.CAT_CLASSES).astype(np.int64)
    strict.require(np.array_equal(live["row"], np.arange(len(ids))) and np.array_equal(live["target"], targets),
                   "Generated predictions changed row order or targets")
    strict.validate_predictions(live["target"], live["prediction"], live["cat_score"])
    with Path(path).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "source_identity", "source_label", "target", "prediction", "cat_score"])
        for i in range(len(ids)):
            writer.writerow([i, bytes(ids[i]).decode("ascii"), int(labels[i]), int(targets[i]),
                             int(live["prediction"][i]), float(live["cat_score"][i])])
        handle.flush()
        os.fsync(handle.fileno())


def final_publication(output, manifest, certificates, postflight):
    """No final-v1 JSON exists if producer postflight or checkpoint joins fail."""
    output = Path(output)
    strict.require(not (output / "matrix.json").exists() and not (output / "ready-for-review.json").exists(),
                   "Preserve existing matrix results")
    identities = [(c["model"], c["trained_on"], c["tested_on"]) for c in manifest["cells"]]
    strict.require(len(identities) == 8 and set(identities) == EXPECTED_CELLS, "Producer requires all eight distinct cells")
    joins = selected_checkpoint_join(manifest, certificates)
    postflight()
    candidate = output / ".matrix-postflight-candidate.json"
    atomic_json(candidate, manifest)
    try:
        verification = verify_matrix(candidate)
        strict.require(verification.get("passed") is True and verification.get("complete") is True, "Strict paired matrix verification failed")
        postflight()
        for domain, certificate in certificates.items():
            strict.require(strict.read_json(output / f"{domain}-selection-certificate.json") == certificate,
                           "Published selection certificate changed during matrix production")
        verify_manifest_references(output, manifest)
    except BaseException as error:
        # Preserve attempted evidence while making an interrupted/failed producer
        # impossible to consume as the final-v1 envelope.
        atomic_json(candidate, {"schema_version": "paired_preprocessing_matrix_progress_v1", "passed": False, "complete": False,
                                "stage": "postflight_or_matrix_verification_failed", "unpublished_manifest": manifest,
                                "error_type": type(error).__name__, "error": str(error)})
        raise
    # Candidate and final reside in the same directory; every relative binding
    # and its exact JSON bytes remain unchanged by this rename.
    candidate.replace(output / "matrix.json")
    atomic_json(output / "matrix-verification.json", verification)
    certificate_refs = {domain: reference(output, output / f"{domain}-selection-certificate.json") for domain in DOMAINS}
    ready = {"schema_version": "paired_preprocessing_ready_for_review_v1", "passed": True, "complete": True,
             "ready_for_review": True, "final_quality_and_slide_review": "pending_external_review",
             "completed_at_utc": datetime.now(timezone.utc).isoformat(),
             "selection_certificates": certificate_refs, "matrix": reference(output, output / "matrix.json"),
             "matrix_verification": reference(output, output / "matrix-verification.json"),
             "identical_selected_checkpoint_join": joins, "cells": manifest["cells"], "limitations": LIMITATIONS}
    atomic_json(output / "ready-for-review.json", ready)
    return ready


def verify_manifest_references(base, manifest):
    expected = {}

    def visit(value):
        if isinstance(value, dict):
            if set(value) == {"path", "sha256"}:
                path = (Path(base) / value["path"]).resolve()
                strict.require(path not in expected or expected[path] == value["sha256"], "Conflicting matrix reference digests")
                expected[path] = value["sha256"]
            else:
                for item in value.values():
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(manifest)
    strict.require(all(strict.sha256(path) == digest for path, digest in expected.items()), "A generated matrix artifact/reference changed")


def build(args):
    strict.require(platform.system() == "Windows" and torch.cuda.is_available()
                   and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5070 Ti",
                   "Matrix generation requires the assigned Windows NVIDIA GeForce RTX5070Ti")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    progress = {"schema_version": "paired_preprocessing_matrix_progress_v1", "passed": False, "complete": False,
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "cells": [], "stage": "preflight",
                "limitations": LIMITATIONS}
    atomic_json(output / "progress.json", progress)
    try:
        data = {"crop": args.crop_data.resolve(), "full_frame": args.full_data.resolve()}
        roots = {"crop": args.crop_runs.resolve(), "full_frame": args.full_runs.resolve()}
        protocols = {"crop": args.crop_protocol.resolve(), "full_frame": args.full_protocol.resolve()}
        folders = {domain: strict.discover_runs(root) for domain, root in roots.items()}
        artifacts = run_artifact_snapshot(folders)
        strict.require(len(artifacts) == 16 * len(RUN_ARTIFACTS), "Both independent eight-run inventories are required")
        inputs_before = input_snapshot(data, protocols, args.full_replays)
        code_before = executable_snapshot()

        def unchanged():
            strict.require(run_artifact_snapshot(folders) == artifacts, "One of the96 immutable run artifacts changed")
            strict.require(input_snapshot(data, protocols, args.full_replays) == inputs_before, "Protocol, source or actual input binding changed")
            strict.require(executable_snapshot() == code_before, "Executable sources changed during matrix production")

        certificates = {
            "crop": strict.verify_experiment(roots["crop"], data["crop"], protocols["crop"]),
            "full_frame": strict.verify_experiment(roots["full_frame"], data["full_frame"], protocols["full_frame"],
                                                  replay_path=args.full_replays.resolve(), require_replay=True),
        }
        for domain, certificate in certificates.items():
            strict.require(certificate.get("passed") is True and certificate.get("complete") is True,
                           f"Strict eight-run preflight failed: {domain}: {certificate.get('errors')}")
            strict.require((certificate["dataset"], certificate["revision"]) == SOURCE_PINS[domain], "Selection-certificate source substitution")
        unchanged()
        for domain, certificate in certificates.items():
            atomic_json(output / f"{domain}-selection-certificate.json", certificate)
        derived = {domain: derive_source_identities(data[domain], domain, output) for domain in DOMAINS}
        require_paired_sources(derived["crop"], derived["full_frame"])
        identity_audit = strict.read_json(data["full_frame"] / "cache/identity-audit.json")
        paired_training = identity_audit.get("reused_exact_previous_image_membership") is True
        frozen_hashes = {domain: strict.sha256(data[domain] / "cache/frozen-indices.npz") for domain in DOMAINS}
        strict.require(not paired_training or frozen_hashes["crop"] == frozen_hashes["full_frame"],
                       "Paired training-membership claim differs from actual frozen index bytes")
        manifest = {"schema_version": "paired_preprocessing_matrix_v1", "inputs": {d: derived[d]["item"] for d in DOMAINS},
                    "checkpoints": {}, "cells": [], "seed": 42, "decision_rule": "raw_logit_argmax", "score_tolerance": 2e-5,
                    "training_photo_membership": "paired" if paired_training else "nonpaired",
                    "paired_training_photo_membership": paired_training, "frozen_membership_sha256": frozen_hashes,
                    "training_membership_audit": reference(output, data["full_frame"] / "cache/identity-audit.json"), "limitations": LIMITATIONS,
                    "platform": platform.system(), "gpu": torch.cuda.get_device_name(), "torch_version": str(torch.__version__),
                    "host": platform.node(), "cuda_version": torch.version.cuda, "batch_size": 256, "workers": args.workers,
                    "default_execution_policy": {"mha_fastpath_enabled": True, "cuda_matmul_fp32_precision": "ieee",
                                                 "cudnn_conv_fp32_precision": "ieee", "cudnn_benchmark": False, "precision": "float32"},
                    "run_artifact_sha256": artifacts, "input_binding_sha256": inputs_before, "executable_sha256": code_before,
                    "full_run_live_replays": reference(output, args.full_replays)}
        for domain in DOMAINS:
            for model in strict.MODELS:
                run = folders[domain][model, 1000000]
                manifest["checkpoints"][f"{model}:{domain}"] = {"checkpoint": reference(output, run / "best.pt"),
                                                              "config": reference(output, run / "config.json"),
                                                              "protocol": reference(output, protocols[domain])}
        selected_checkpoint_join(manifest, certificates)
        (output / "cells").mkdir()
        torch.set_num_threads(4)
        loaders = {}
        try:
            for domain in DOMAINS:
                dataset = CachedImages(data[domain] / "cache", "validation", np.arange(50000, dtype=np.int64))
                loaders[domain] = make_loader(dataset, 256, args.workers)
            with keep_windows_awake(), fixed_evaluation_policy():
                for model_name in strict.MODELS:
                    for trained in DOMAINS:
                        run = folders[trained][model_name, 1000000]
                        checkpoint_ref = manifest["checkpoints"][f"{model_name}:{trained}"]
                        model, checkpoint = load_checkpoint(run / "best.pt", torch.device("cuda"))
                        strict.require(checkpoint["model_config"]["name"] == model_name, "Selected architecture differs")
                        strict.require(all(not tensor.is_floating_point() or tensor.dtype == torch.float32
                                           for tensor in list(model.parameters()) + list(model.buffers())), "Matrix models must run FP32")
                        if model_name == "cnn":
                            model.to(memory_format=torch.channels_last)
                        try:
                            for tested in DOMAINS:
                                source, item = derived[tested], manifest["inputs"][tested]
                                prefix = output / "cells" / f"{model_name}_trained-{trained}_tested-{tested}"
                                metrics_path, csv_path, replay_path = prefix.with_suffix(".metrics.json"), prefix.with_suffix(".csv"), prefix.with_suffix(".replay.json")
                                evaluated, live, generation_guard, generation_policy = actual_pass(model, checkpoint, loaders[tested], model_name)
                                same_input = None
                                if trained == tested:
                                    same_input = producer.compare_live_predictions(load_predictions(run / "test-predictions.csv", source["labels"]), live, source["labels"])
                                    strict.require(same_input["passed"], "Same-input cell differs from original selected-run CSV")
                                write_predictions(csv_path, source["ids"], source["labels"], live)
                                metrics = strict.recompute(live["target"], live["prediction"], live["cat_score"])
                                cats = int(np.isin(source["labels"], strict.CAT_CLASSES).sum())
                                metrics.update(images=50000, cat_count=cats, negative_count=50000 - cats, loss=evaluated["loss"])
                                atomic_json(metrics_path, metrics)
                                _, replay_live, replay_guard, replay_policy = actual_pass(model, checkpoint, loaders[tested], model_name)
                                comparison = producer.compare_live_predictions(load_predictions(csv_path, source["labels"]), replay_live, source["labels"])
                                strict.require(comparison["passed"], "Fresh live replay differs from generated matrix CSV")
                                cell = {"model": model_name, "trained_on": trained, "tested_on": tested, "training_images": 1000000,
                                        "rows": 50000, "checkpoint_sha256": checkpoint_ref["checkpoint"]["sha256"],
                                        "protocol_sha256": checkpoint_ref["protocol"]["sha256"],
                                        "input_images_sha256": item["images"]["sha256"], "source_ids_sha256": item["source_ids"]["sha256"],
                                        "source_labels_sha256": item["labels"]["sha256"], "cross_preprocessing_override": trained != tested,
                                        "execution_semantics": checkpoint.get("execution_semantics"), "generation_raw_logit_validation": generation_guard,
                                        "generation_execution_policy": generation_policy, "same_input_original_csv_comparison": same_input,
                                        "predictions": reference(output, csv_path), "metrics": reference(output, metrics_path)}
                                replay = {**{key: value for key, value in cell.items() if key not in ("predictions", "metrics")},
                                          "schema_version": "prediction_replay_v1", "device": "cuda", "decision_rule": "raw_logit_argmax",
                                          "predictions_sha256": cell["predictions"]["sha256"], "batch_size": 256,
                                          "workers": args.workers,
                                          "raw_logit_validation": replay_guard, "actual_execution_policy": replay_policy, **comparison}
                                strict.verify_replay_receipt(replay, {"rows": 50000}, execution_semantics=checkpoint.get("execution_semantics"))
                                atomic_json(replay_path, replay)
                                cell["replay_receipt"] = reference(output, replay_path)
                                manifest["cells"].append(cell)
                                progress.update(stage="guarded_matrix_passes", cells=manifest["cells"])
                                atomic_json(output / "progress.json", progress)
                        finally:
                            del model
        finally:
            for loader in loaders.values():
                close_loader(loader)

        def postflight():
            unchanged()
            selected_checkpoint_join(manifest, certificates)
            for domain in DOMAINS:
                checked = strict.verify_experiment(roots[domain], data[domain], protocols[domain],
                                                   replay_path=args.full_replays.resolve() if domain == "full_frame" else None,
                                                   require_replay=domain == "full_frame")
                strict.require(checked == certificates[domain], "Strict selection/data postflight differs from preflight certificate")
            unchanged()

        ready = final_publication(output, manifest, certificates, postflight)
        progress.update(stage="ready_for_external_review", ready_certificate=reference(output, output / "ready-for-review.json"))
        atomic_json(output / "progress.json", progress)
        return ready
    except BaseException as error:
        progress.update(stage="failed", error_type=type(error).__name__, error=str(error))
        atomic_json(output / "progress.json", progress)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-runs", type=Path, required=True)
    parser.add_argument("--full-protocol", type=Path, required=True)
    parser.add_argument("--full-replays", type=Path, required=True, help="Completed actual live prediction_replay_v1 envelope for all8 corrected runs")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing paths are rejected")
    parser.add_argument("--full-data", type=Path, default=DEFAULT_FULL_DATA)
    parser.add_argument("--crop-runs", type=Path, default=ROOT / strict.DEFAULT_RUNS)
    parser.add_argument("--crop-data", type=Path, default=ROOT / strict.DEFAULT_DATA)
    parser.add_argument("--crop-protocol", type=Path, default=ROOT / strict.DEFAULT_PROTOCOL)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Preserve existing matrix outputs; choose a new directory")
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    build(args)
    print(json.dumps({"ready_for_review": True, "output": str(args.output.resolve()), "quality_and_slide_review": "pending"}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
