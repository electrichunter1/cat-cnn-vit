"""Recompute the fixed-model cross-domain matrix and verify actual heatmap inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation.verify_imagenet_scale_results import recompute


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def metrics(rows):
    return recompute([int(r["target"]) for r in rows],
                     [int(r["prediction"]) for r in rows],
                     [float(r["cat_score"]) for r in rows])


def compare(actual, recorded):
    for key, value in actual.items():
        if not np.allclose(value, recorded[key], rtol=0, atol=1e-12):
            raise ValueError(f"Independently recomputed metric differs: {key}")


def relative_image(path):
    normalized = str(path).replace("\\", "/")
    return normalized.split("downloaded_images/", 1)[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/imagenet128_scale_20261028"))
    parser.add_argument("--cache", type=Path, default=Path("data/external/imagenet128/cache"))
    args = parser.parse_args()
    explanations = args.report / "explanations_1m"
    methods = json.loads((explanations / "methods_and_equivalence.json").read_text())
    source_labels = np.load(args.cache / "validation-labels.npy", allow_pickle=False)
    pixels = np.load(args.cache / "validation-images.npy", mmap_mode="r", allow_pickle=False)
    frozen = np.load(args.cache / "frozen-indices.npz", allow_pickle=False)
    balanced = set(frozen["balanced_test"].tolist())
    old_manifest = read_csv(Path("runs/cnn_all_100808_images_seed42_20261014/test/manifest.csv"))
    if len(old_manifest) != 1232 or sum(int(r["target"]) for r in old_manifest) != 1038:
        raise ValueError("Historical test membership changed")
    matrix = []
    for model in ("cnn", "vit"):
        old_new = read_csv(explanations / f"cross_domain_{model}_predictions.csv")
        new_new = read_csv(Path(f"runs/imagenet128_scale_20261028/{model}_1000000_seed42/test-predictions.csv"))
        for trained, rows in (("old_openimages", old_new), ("imagenet_1m", new_new)):
            if len(rows) != 50000:
                raise ValueError("Official test is not the full 50,000 rows")
            for index, row in enumerate(rows):
                if (int(row["index"]) != index or int(row["source_label"]) != source_labels[index]
                        or int(row["target"]) != int(source_labels[index] in (281, 282, 283, 284, 285))):
                    raise ValueError("Official test membership or binary source labels differ")
            actual = metrics(rows)
            recorded = (methods["cross_domain"][model]["metrics"] if trained == "old_openimages"
                        else json.loads(Path(f"runs/imagenet128_scale_20261028/{model}_1000000_seed42/result.json").read_text())["natural_test"])
            compare(actual, recorded)
            matrix.append({"model": model, "trained_on": trained, "tested_on": "imagenet_official_validation",
                           "images": 50000, "cat_count": 250, "metrics": actual,
                           "frozen_balanced500_metrics": metrics([r for r in rows if int(r["index"]) in balanced])})
            folder = args.report / "cross_domain" / f"{trained}_{model}_on_old1232"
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
        for name in ("cnn", "vit"):
            if row[f"{name}_saved_prediction"] != row[f"{name}_live_prediction"] or row[f"{name}_score_abs_error"] > 2e-5:
                raise ValueError("Explanation changed a selected prediction or exceeded original tolerance")
    if methods["equivalence"]["rollout_max_logit_abs_error"] > 2e-5:
        raise ValueError("Instrumented rollout failed original native-forward tolerance")
    result = {"passed": True, "matrix": matrix, "actual_heatmap_inputs_verified": len(methods["selected_examples"]),
              "native_rollout_max_logit_abs_error": methods["equivalence"]["rollout_max_logit_abs_error"],
              "method": "Independent CSV confusion counts and direct pairwise AUC with tie half-credit, actual frozen test paths/targets, original source indices, numeric maps and exact cached input bytes.",
              "scope": "Fixed saved checkpoints and argmax rule; no fitting, threshold selection or additional training.",
              "limitations": ["Sources differ in labels, prevalence, preprocessing and training recipe. The matrix does not isolate data quantity or a single cause.",
                              "One seed; tiny models trained from scratch. No confidence intervals or convergence claim.",
                              "Illustrative heatmaps are not population estimates or proof of object-level causal recognition."]}
    path = args.report / "cross-domain-verification.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"passed": True, "matrix_cells": len(matrix), "heatmap_inputs_verified": len(methods["selected_examples"]), "output": str(path)}))


if __name__ == "__main__":
    main()
