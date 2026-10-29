"""Historical cross-domain audit, or strict paired crop/full-frame 2x2 controls.

With no arguments, audit only the original cropped/OpenImages report. New
full-frame reports MUST use --matrix; this never falls back to historical rows.

Matrix schema (paths relative to the matrix JSON; every REF={path,sha256}):
  schema_version: "paired_preprocessing_matrix_v1"
  inputs: {crop: INPUT, full_frame: INPUT}
  INPUT: {cache_audit:REF, images:REF, labels:REF, source_ids:REF,
          source_identity_receipt:REF}
  source_identity_receipt JSON: {dataset,revision,split:"validation",rows,
    cache_audit_sha256,source_ids_sha256,source_labels_sha256,
    all_rows_verified:true,method:"exact filenames/labels from pinned source"}
  checkpoints: {"cnn:crop":CHECKPOINT, "cnn:full_frame":CHECKPOINT,
                "vit:crop":CHECKPOINT, "vit:full_frame":CHECKPOINT}
  CHECKPOINT: {checkpoint:REF,config:REF,protocol:REF}
  cells: [eight CELL objects, one per model x trained_on x tested_on]
  CELL: {model,trained_on:"crop"|"full_frame",tested_on:"crop"|"full_frame",
    predictions:REF,metrics:REF,metrics_key:optional JSON key,
    checkpoint_sha256,protocol_sha256,input_images_sha256,source_ids_sha256,
    source_labels_sha256,rows,training_images:1000000,cross_preprocessing_override:bool,
    execution_semantics, replay_receipt:REF}
  predictions CSV columns: index,source_identity,source_label,target,prediction,
    cat_score; all 50,000 rows in official order. IDs are nonempty unique NPY
    string arrays, identical across inputs. Images are actual uint8 NCHW NPY.
  metrics JSON must contain accuracy, balanced_accuracy, cat_precision,
    cat_recall, not_cat_recall, cat_f1, not_cat_f1, macro_f1,
    confusion_matrix, roc_auc, images, cat_count and negative_count.
  replay_receipt JSON uses prediction_replay_v1 entry fields described by
    verify_imagenet_scale_results, plus trained_on,tested_on,source_ids_sha256.

The source-ID derivation and raw-logit replay are separately produced receipts,
not live source decoding/inference by this tool. Training-selection certification
belongs to the strict eight-run verifier. --allow-incomplete NEVER passes final.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation.verify_imagenet_scale_results import (
    CAT_CLASSES, DATASET, REVISION, FULL_DATASET, FULL_REVISION, DEFAULT_RUNS,
    compare_metrics, load_approved_protocol, load_checkpoint_cpu, read_json,
    recompute, require, sha256, validate_checkpoint, validate_predictions,
    verify_replay_receipt, validate_recorded_counts,
)
from data.full_frame import validate_full_frame_spec

DEFAULT_REPORT = Path("reports/imagenet128_scale_20261028")
DEFAULT_CACHE = Path("data/external/imagenet128/cache")
DEFAULT_REFERENCE_RUNS = Path("runs")
INPUT_TYPES = ("crop", "full_frame")
EXPECTED_CELLS = {(m, trained, tested) for m in ("cnn", "vit") for trained in INPUT_TYPES for tested in INPUT_TYPES}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def metrics(rows):
    return recompute([int(r["target"]) for r in rows],
                     [int(r["prediction"]) for r in rows],
                     [float(r["cat_score"]) for r in rows])


def compare(actual, recorded):
    compare_metrics(actual, recorded, "cross-domain")


def relative_image(path):
    normalized = str(path).replace("\\", "/")
    return normalized.split("downloaded_images/", 1)[-1]


def validate_explanation_scalars(methods):
    def bounded(value, label):
        require(isinstance(value, (int, float)) and np.isfinite(value) and 0 <= value <= 2e-5,
                f"{label} must be finite, nonnegative and within the original tolerance")
    for row in methods["selected_examples"]:
        for name in ("cnn", "vit"):
            require(row[f"{name}_saved_prediction"] == row[f"{name}_live_prediction"],
                    "Explanation changed a selected prediction")
            bounded(row[f"{name}_score_abs_error"], f"{name} selected score error")
    bounded(methods["equivalence"]["rollout_max_logit_abs_error"], "Native/rollout logit error")


def verify_historical(report, cache, runs, reference_runs):
    """Only the preserved cropped/ImageNet versus OpenImages experiment."""
    audit = read_json(cache / "cache-audit.json")
    require((audit.get("dataset"), audit.get("revision")) == (DATASET, REVISION),
            "Historical mode only accepts the pinned cropped cache; use --matrix for full-frame")
    explanations = report / "explanations_1m"
    methods = json.loads((explanations / "methods_and_equivalence.json").read_text())
    validate_explanation_scalars(methods)
    source_labels = np.load(cache / "validation-labels.npy", allow_pickle=False)
    pixels = np.load(cache / "validation-images.npy", mmap_mode="r", allow_pickle=False)
    frozen = np.load(cache / "frozen-indices.npz", allow_pickle=False)
    balanced = set(frozen["balanced_test"].tolist())
    old_manifest = read_csv(reference_runs / "cnn_all_100808_images_seed42_20261014/test/manifest.csv")
    if len(old_manifest) != 1232 or sum(int(r["target"]) for r in old_manifest) != 1038:
        raise ValueError("Historical test membership changed")
    matrix = []
    for model in ("cnn", "vit"):
        run = runs / f"{model}_1000000_seed42"
        protocol = read_json(run / "config.json")["protocol"]
        require((protocol.get("dataset"), protocol.get("revision")) == (DATASET, REVISION),
                "Historical mode cannot read full-frame/new-source runs; use --matrix")
        reference = reference_runs / f"{model}_all_100808_images_seed42_20261014/best.pt"
        require(sha256(reference) == methods["cross_domain"][model]["checkpoint_sha256"], "Historical reference checkpoint changed")
        old_new = read_csv(explanations / f"cross_domain_{model}_predictions.csv")
        new_new = read_csv(run / "test-predictions.csv")
        for trained, rows in (("old_openimages", old_new), ("imagenet_1m", new_new)):
            if len(rows) != 50000:
                raise ValueError("Official test is not the full 50,000 rows")
            for index, row in enumerate(rows):
                if (int(row["index"]) != index or int(row["source_label"]) != source_labels[index]
                        or int(row["target"]) != int(source_labels[index] in (281, 282, 283, 284, 285))):
                    raise ValueError("Official test membership or binary source labels differ")
            actual = metrics(rows)
            recorded = (methods["cross_domain"][model]["metrics"] if trained == "old_openimages"
                        else read_json(run / "result.json")["natural_test"])
            compare(actual, recorded)
            matrix.append({"model": model, "trained_on": trained, "tested_on": "imagenet_official_validation",
                           "images": 50000, "cat_count": 250, "metrics": actual,
                           "frozen_balanced500_metrics": metrics([r for r in rows if int(r["index"]) in balanced])})
            folder = report / "cross_domain" / f"{trained}_{model}_on_old1232"
            old_rows = read_csv(folder / "predictions.csv")
            if len(old_rows) != len(old_manifest):
                raise ValueError("Historical test length differs")
            for row, expected in zip(old_rows, old_manifest, strict=True):
                if relative_image(row["path"]) != relative_image(expected["path"]) or row["target"] != expected["target"]:
                    raise ValueError("Historical paths, order or labels differ")
            actual_old = metrics(old_rows)
            recorded_old = json.loads((folder / "metrics.json").read_text())
            compare(actual_old, recorded_old)
            if recorded_old["device"] != "cuda":
                raise ValueError("Cross-domain replay was not on requested CUDA")
            matrix.append({"model": model, "trained_on": trained, "tested_on": "old_openimages_frozen_test",
                           "images": 1232, "cat_count": 1038, "metrics": actual_old})
    for row in methods["selected_examples"]:
        index = row["index"]
        with np.load(explanations / row["arrays"], allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["input_rgb_uint8"], pixels[index])
            if hashlib.sha256(pixels[index].tobytes()).hexdigest() != row["input_pixel_sha256"]:
                raise ValueError("Selected figure input hash mismatch")
            for key, values in arrays.items():
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite explanation array: {index}/{key}")
            np.testing.assert_allclose(arrays["vit_rollout"].sum(), 1, rtol=0, atol=1e-6)
    result = {"passed": True, "complete": True, "mode": "historical_cropped_openimages", "matrix": matrix, "actual_heatmap_inputs_verified": len(methods["selected_examples"]),
              "native_rollout_max_logit_abs_error": methods["equivalence"]["rollout_max_logit_abs_error"],
              "method": "Independent CSV confusion counts and direct pairwise AUC with tie half-credit, actual frozen test paths/targets, original source indices, numeric maps and exact cached input bytes.",
              "scope": "Fixed saved checkpoints and argmax rule; no fitting, threshold selection or additional training.",
              "limitations": ["Sources differ in labels, prevalence, preprocessing and training recipe. The matrix does not isolate data quantity or a single cause.",
                              "One seed; tiny models trained from scratch. No confidence intervals or convergence claim.",
                              "Illustrative heatmaps are not population estimates or proof of object-level causal recognition."]}
    return result


def verified_ref(base, ref):
    path = (base / ref["path"]).resolve()
    require(sha256(path) == ref["sha256"], f"Matrix reference hash differs: {path}")
    return path


def verify_matrix_input(base, name, item, rows):
    paths = {key: verified_ref(base, item[key]) for key in ("cache_audit", "images", "labels", "source_ids", "source_identity_receipt")}
    audit = read_json(paths["cache_audit"])
    expected = (DATASET, REVISION) if name == "crop" else (FULL_DATASET, FULL_REVISION)
    require((audit.get("dataset"), audit.get("revision")) == expected, "Matrix input dataset/revision substitution")
    if name == "full_frame":
        validate_full_frame_spec(audit.get("preprocessing_spec"))
        require(audit.get("input_preprocessing") == "letterbox", "Full-frame matrix input must be letterbox")
    else:
        require(audit.get("input_preprocessing") != "letterbox" and "preprocessing_spec" not in audit, "Cropped matrix input mislabeled full-frame")
    split = audit["splits"]["validation"]
    require(split.get("rows") == rows and split.get("all_images_decoded") is True, "Matrix input decode/count audit incomplete")
    require(name != "full_frame" or split.get("every_source_box_is_entire_oriented_photograph") is True, "Missing full-frame source-box evidence")
    for key in ("images", "labels"):
        records = [r for r in split["cache_files"] if Path(r["path"]).name == paths[key].name]
        require(len(records) == 1 and records[0]["sha256"] == item[key]["sha256"] and records[0]["bytes"] == paths[key].stat().st_size,
                "Matrix pixels/labels are not the audited cache bytes")
    images = np.load(paths["images"], mmap_mode="r", allow_pickle=False)
    labels = np.load(paths["labels"], allow_pickle=False)
    ids = np.load(paths["source_ids"], allow_pickle=False)
    require(images.shape == (rows, 3, 128, 128) and images.dtype == np.uint8, "Matrix images must be actual uint8 NCHW inputs")
    require(labels.shape == (rows,) and labels.dtype.kind in "iu" and ((labels >= 0) & (labels < 1000)).all(), "Invalid matrix source labels")
    if rows == 50000:
        require(np.isin(labels, CAT_CLASSES).sum() == 250 and all((labels == c).sum() == 50 for c in CAT_CLASSES),
                "Official matrix domestic-cat counts differ")
    require(ids.shape == (rows,) and ids.dtype.kind in "SU" and len(np.unique(ids)) == rows, "Invalid/duplicate matrix source IDs")
    ids = ids.astype(str)
    require(all(bool(value.strip()) for value in ids), "Empty matrix source identity")
    derivation = read_json(paths["source_identity_receipt"])
    for key, value in {"dataset": expected[0], "revision": expected[1], "split": "validation", "rows": rows,
                       "cache_audit_sha256": item["cache_audit"]["sha256"], "source_ids_sha256": item["source_ids"]["sha256"],
                       "source_labels_sha256": item["labels"]["sha256"]}.items():
        require(derivation.get(key) == value, f"Source identity derivation receipt differs: {key}")
    require(derivation.get("all_rows_verified") is True and isinstance(derivation.get("method"), str) and bool(derivation["method"].strip()),
            "Full source-ID derivation receipt is required")
    return {"ids": ids, "labels": labels, "audit": audit}


def verify_matrix(path, *, allow_incomplete=False, expected_rows=50000):
    """expected_rows is injectable for tiny CPU fixtures; CLI always uses 50,000."""
    manifest, base = read_json(path), Path(path).resolve().parent
    require(manifest.get("schema_version") == "paired_preprocessing_matrix_v1", "Unsupported matrix schema")
    require(set(manifest["inputs"]) == set(INPUT_TYPES), "Both crop/full-frame matrix inputs are required")
    inputs = {name: verify_matrix_input(base, name, manifest["inputs"][name], expected_rows) for name in INPUT_TYPES}
    require(np.array_equal(inputs["crop"]["ids"], inputs["full_frame"]["ids"])
            and np.array_equal(inputs["crop"]["labels"], inputs["full_frame"]["labels"]), "Matrix crop/full-frame source IDs/order/labels are not paired")
    checkpoint_keys = {f"{m}:{name}" for m in ("cnn", "vit") for name in INPUT_TYPES}
    require(set(manifest["checkpoints"]) == checkpoint_keys, "Four explicit matrix checkpoints are required")
    checkpoints = {}
    for key, entry in manifest["checkpoints"].items():
        model, trained = key.split(":")
        refs = {name: verified_ref(base, entry[name]) for name in ("checkpoint", "config", "protocol")}
        protocol, digest = load_approved_protocol(refs["protocol"])
        expected_dataset = DATASET if trained == "crop" else FULL_DATASET
        require(protocol["dataset"] == expected_dataset, "Matrix training-source substitution")
        require(protocol["cache_audit_sha256"] == manifest["inputs"][trained]["cache_audit"]["sha256"],
                "Matrix checkpoint protocol/cache audit binding differs")
        config = read_json(refs["config"])
        require(config.get("protocol") == protocol and config.get("protocol_sha256") == digest and config.get("model") == model
                and config.get("training_images") == 1000000, "Matrix checkpoint/config/protocol binding differs")
        checkpoint, _ = load_checkpoint_cpu(refs["checkpoint"])
        validate_checkpoint(checkpoint, config, checkpoint["epoch"])
        checkpoints[key] = {"protocol_sha256": digest, "checkpoint_sha256": entry["checkpoint"]["sha256"],
                            "execution_semantics": checkpoint.get("execution_semantics")}
    found, matrix = set(), []
    for cell in manifest["cells"]:
        triple = (cell["model"], cell["trained_on"], cell["tested_on"])
        require(triple in EXPECTED_CELLS and triple not in found, "Unexpected/duplicate matrix cell")
        found.add(triple)
        model, trained, tested = triple
        checkpoint = checkpoints[f"{model}:{trained}"]
        item, source = manifest["inputs"][tested], inputs[tested]
        bindings = {"model": model, "trained_on": trained, "tested_on": tested, "training_images": 1000000, **checkpoint,
                    "input_images_sha256": item["images"]["sha256"], "source_ids_sha256": item["source_ids"]["sha256"],
                    "source_labels_sha256": item["labels"]["sha256"], "rows": expected_rows}
        for key, value in bindings.items():
            require(key in cell and cell[key] == value, f"Matrix cell binding differs: {key}")
        require(cell.get("cross_preprocessing_override") is (trained != tested), "Matrix cross-preprocessing override must be explicit")
        predictions_path = verified_ref(base, cell["predictions"])
        rows = read_csv(predictions_path)
        require(len(rows) == expected_rows, "Matrix predictions do not cover all official rows")
        for index, row in enumerate(rows):
            require(int(row["index"]) == index and row["source_identity"] == source["ids"][index]
                    and int(row["source_label"]) == source["labels"][index]
                    and int(row["target"]) == int(source["labels"][index] in CAT_CLASSES), "Matrix prediction source identity/order/target differs")
        actual = metrics(rows)
        _, _, _, boundary = validate_predictions([int(r["target"]) for r in rows], [int(r["prediction"]) for r in rows], [float(r["cat_score"]) for r in rows])
        recorded = read_json(verified_ref(base, cell["metrics"]))
        if cell.get("metrics_key") is not None:
            recorded = recorded[cell["metrics_key"]]
        compare(actual, recorded)
        validate_recorded_counts(recorded, expected_rows, int(np.isin(source["labels"], CAT_CLASSES).sum()), "matrix")
        replay = read_json(verified_ref(base, cell["replay_receipt"]))
        replay_bindings = {key: value for key, value in bindings.items() if key != "execution_semantics"}
        replay_bindings["predictions_sha256"] = cell["predictions"]["sha256"]
        verify_replay_receipt(replay, replay_bindings, execution_semantics=checkpoint["execution_semantics"])
        matrix.append({"model": model, "trained_on": trained, "tested_on": tested, "available_checks_passed": True,
                       "checkpoint_sha256": checkpoint["checkpoint_sha256"], "protocol_sha256": checkpoint["protocol_sha256"],
                       "metrics": actual, "rounding_boundary": boundary, "predictions_sha256": cell["predictions"]["sha256"]})
    require(allow_incomplete or found == EXPECTED_CELLS, "Expected all eight paired matrix cells")
    complete = not allow_incomplete and found == EXPECTED_CELLS
    return {"passed": complete, "complete": complete, "mode": "paired_preprocessing_matrix_progress" if allow_incomplete else "paired_preprocessing_matrix",
            "matrix": matrix, "matrix_cells_verified": len(matrix), "missing_cells": [list(c) for c in sorted(EXPECTED_CELLS - found)],
            "source_rows_paired": expected_rows, "matrix_manifest_sha256": sha256(path),
            "scope": "Supplied fixed-checkpoint matrix; source-identity derivation and full-test CUDA raw-logit replay receipts are hash-bound. No live decoding/inference or training-selection certification.",
            "limitations": ["Crop/full-frame inputs also change object scale, padding and interpolation.",
                            "Recorded execution policies may differ between historical and corrected checkpoints; not a cropping-only causal claim.",
                            "One seed and reused test data; source-primary negatives do not prove cat absence."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--runs", type=Path, help="Historical ImageNet run root; never used by --matrix")
    parser.add_argument("--reference-runs", type=Path, help="Historical OpenImages run root")
    parser.add_argument("--historical", action="store_true", help="Explicitly allow relocated historical report/run paths")
    parser.add_argument("--matrix", type=Path, help="Explicit paired_preprocessing_matrix_v1 manifest")
    parser.add_argument("--allow-incomplete", action="store_true", help="Matrix progress only; passed/complete remain false")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.matrix is not None:
        if args.runs is not None or args.reference_runs is not None or args.historical:
            parser.error("--matrix owns all paths; do not combine with historical run options")
        result = verify_matrix(args.matrix, allow_incomplete=args.allow_incomplete)
        output = args.output or args.matrix.with_name(args.matrix.stem + "-verification.json")
    else:
        changed = args.report.resolve() != DEFAULT_REPORT.resolve() or args.cache.resolve() != DEFAULT_CACHE.resolve() or args.runs is not None or args.reference_runs is not None
        if changed and not (args.historical and args.runs is not None and args.reference_runs is not None):
            parser.error("New paths require --matrix, or explicit --historical --runs --reference-runs for a relocated historical audit")
        if args.allow_incomplete:
            parser.error("--allow-incomplete is supported only by the explicit paired matrix mode")
        result = verify_historical(args.report, args.cache, args.runs or DEFAULT_RUNS, args.reference_runs or DEFAULT_REFERENCE_RUNS)
        output = args.output or args.report / "cross-domain-verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"passed": result["passed"], "complete": result["complete"], "matrix_cells": len(result["matrix"]), "output": str(output)}))
    return 0 if result["passed"] or args.allow_incomplete else 1


if __name__ == "__main__":
    raise SystemExit(main())
