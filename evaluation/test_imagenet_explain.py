"""Small, synthetic cache/CSV/interpretation checks; never a trained benchmark."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from data.cat_data import CLASS_TO_IDX
from evaluation.imagenet_explain import (CAT_SOURCE_LABELS, checked_checkpoint,
                                         load_cache, load_predictions, select_indices,
                                         sha256, tensor_from_cache)
from training.train import make_model


class ImageNetExplanationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images_path = self.root / "images.npy"
        self.labels_path = self.root / "labels.npy"
        self.images = np.random.default_rng(141).integers(0, 256, (8, 3, 128, 128), dtype=np.uint8)
        self.labels = np.array([281, 0, 282, 50, 283, 200, 284, 999], dtype=np.int64)
        np.save(self.images_path, self.images)
        np.save(self.labels_path, self.labels)
        self.csv = self.root / "predictions.csv"

    def write_predictions(self, rows, path=None):
        path = path or self.csv
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def valid_rows(self):
        return [{"index": i, "target": int(label in CAT_SOURCE_LABELS), "prediction": i % 2,
                 "cat_score": .8 if i % 2 else .2, "source_label": int(label)}
                for i, label in enumerate(self.labels)]

    def test_cache_rejects_wrong_shape_dtype_and_source_labels(self):
        images, labels = load_cache(self.images_path, self.labels_path)
        self.assertIsInstance(images, np.memmap)
        self.assertEqual(images.shape, (8, 3, 128, 128))
        self.assertEqual(labels.dtype, np.int64)
        cases = [(self.images.transpose(0, 2, 3, 1), self.labels, "shape"),
                 (self.images.astype(np.float32), self.labels, "uint8"),
                 (self.images, self.labels[:-1], "matching"),
                 (self.images, self.labels.astype(float), "integer"),
                 (self.images, np.array([1000] * 8, dtype=np.int64), "zero-based")]
        for images, labels, error in cases:
            with self.subTest(error=error):
                np.save(self.images_path, images)
                np.save(self.labels_path, labels)
                with self.assertRaisesRegex(ValueError, error):
                    load_cache(self.images_path, self.labels_path)

    def test_predictions_reject_shifted_labels_indices_and_invalid_scores(self):
        self.write_predictions(self.valid_rows())
        rows = load_predictions(self.csv, self.labels)
        self.assertEqual(len(rows), 8)
        for key, value, error in [("target", 0, "target conflicts"),
                                  ("source_label", 285, "source_label conflicts"),
                                  ("index", 80, "outside"), ("cat_score", float("nan"), "finite"),
                                  ("prediction", 1, "decision rule")]:
            with self.subTest(key=key):
                bad = self.valid_rows()
                bad[0][key] = value
                self.write_predictions(bad)
                with self.assertRaisesRegex(ValueError, error):
                    load_predictions(self.csv, self.labels)
        self.write_predictions(self.valid_rows() + self.valid_rows()[:1])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            load_predictions(self.csv, self.labels)
        # source_label is optional; binary target is still checked against the cache.
        minimal = [{k: v for k, v in row.items() if k != "source_label"} for row in self.valid_rows()]
        self.write_predictions(minimal)
        self.assertEqual(len(load_predictions(self.csv, self.labels)), 8)
        with self.assertRaisesRegex(ValueError, "exactly the same"):
            select_indices({"cnn": rows, "vit": {0: rows[0]}}, 8)

    def test_both_models_explain_actual_cache_pixels_and_cross_domain_contract(self):
        checkpoints, prediction_paths = {}, {}
        for name, seed in (("cnn", 3), ("vit", 4)):
            torch.manual_seed(seed)
            model = make_model(name).eval()
            checkpoint = self.root / (name + ".pt")
            torch.save({"model_config": {"name": name, "image_size": 128},
                        "model_state_dict": model.state_dict(), "class_to_idx": CLASS_TO_IDX,
                        "epoch": 0}, checkpoint)
            checkpoints[name] = checkpoint
            with torch.inference_mode():
                scores = model(tensor_from_cache(self.images, list(range(8)))).softmax(1)[:, 1].numpy()
            rows = [{"index": i, "target": int(self.labels[i] in CAT_SOURCE_LABELS),
                     "prediction": int(score > .5), "cat_score": float(score),
                     "source_label": int(self.labels[i])} for i, score in enumerate(scores)]
            prediction_paths[name] = self.write_predictions(rows, self.root / (name + ".csv"))
        with self.assertRaisesRegex(ValueError, "must contain a vit"):
            checked_checkpoint(checkpoints["cnn"], "vit")
        hashes = {name: sha256(path) for name, path in checkpoints.items()}
        output = self.root / "explained"
        command = [sys.executable, "-m", "evaluation.imagenet_explain",
                   "--cnn-checkpoint", str(checkpoints["cnn"]), "--vit-checkpoint", str(checkpoints["vit"]),
                   "--images", str(self.images_path), "--labels", str(self.labels_path),
                   "--cnn-predictions", str(prediction_paths["cnn"]),
                   "--vit-predictions", str(prediction_paths["vit"]),
                   "--output", str(output), "--examples", "4", "--threads", "2",
                   "--cross-domain-cnn-checkpoint", str(checkpoints["cnn"]),
                   "--cross-domain-device", "cpu", "--batch-size", "4"]
        repo = Path(__file__).resolve().parents[1]
        completed = subprocess.run(command, cwd=repo, text=True, capture_output=True, timeout=90)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads((output / "methods_and_equivalence.json").read_text())
        self.assertEqual(len(result["selected_examples"]), 4)
        self.assertLessEqual(result["equivalence"]["rollout_max_logit_abs_error"], 2e-5)
        self.assertEqual(result["equivalence"]["saved_live_prediction_disagreements_on_examples"], {"cnn": 0, "vit": 0})
        for row in result["selected_examples"]:
            with np.load(output / row["arrays"], allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["input_rgb_uint8"], self.images[row["index"]])
                self.assertEqual(arrays["cnn_gradcam"].shape, (16, 16))
                for name in ("vit_rollout", "cnn_occlusion", "vit_occlusion"):
                    self.assertEqual(arrays[name].shape, (8, 8))
                    self.assertTrue(np.isfinite(arrays[name]).all())
                np.testing.assert_allclose(arrays["vit_rollout"].sum(), 1, atol=1e-6)
            self.assertTrue((output / row["figure"]).is_file())
        for row in result["slide_cases"]:
            with Image.open(output / row["file"]) as image:
                self.assertEqual(image.size, (3200, 640))
        self.assertEqual(result["cross_domain"]["cnn"]["images"], 8)
        confusion = result["cross_domain"]["cnn"]["metrics"]["confusion_matrix"]
        self.assertEqual(sum(map(sum, confusion)), 8)
        for name, path in checkpoints.items():
            self.assertEqual(sha256(path), hashes[name])
        again = subprocess.run(command, cwd=repo, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("Refusing to overwrite", again.stderr)


if __name__ == "__main__":
    unittest.main()
