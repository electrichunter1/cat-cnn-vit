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
from evaluation.imagenet_explain import (CAT_SOURCE_LABELS, SOFTMAX_BOUNDARY_LOWER,
                                         SOFTMAX_BOUNDARY_UPPER, checked_checkpoint,
                                         load_cache, load_predictions, select_indices,
                                         sha256, tensor_from_cache, fixed_indices)
from training.train import make_model
from evaluation.interpret import occlusion, vit_rollout
from training.imagenet_scale import preprocess_batch


class ImageNetExplanationTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA native-forward explanation check")
    def test_cuda_rollout_and_cache_preprocessing_match_native_forward(self):
        torch.manual_seed(118)
        images = np.random.default_rng(118).integers(0, 256, (2, 3, 128, 128), dtype=np.uint8)
        previous_matmul = torch.backends.cuda.matmul.fp32_precision
        previous_conv = torch.backends.cudnn.conv.fp32_precision
        try:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
            x = tensor_from_cache(images, [0, 1], "cuda")
            expected = preprocess_batch(torch.from_numpy(images), torch.device("cuda"))
            torch.testing.assert_close(x, expected, rtol=0, atol=0)
            model = make_model("vit").eval().cuda()
            with torch.no_grad():
                native = model(x)
            heat, replay, attention = vit_rollout(model, x, "tanh")
            torch.testing.assert_close(replay, native, rtol=1e-5, atol=2e-5)
            self.assertEqual(heat.shape, (8, 8))
            self.assertEqual(len(attention), 4)
            score, margin, logits = occlusion(model, x[:1])
            self.assertEqual(score.shape, (8, 8))
            self.assertTrue(np.isfinite(margin).all())
            self.assertEqual(logits.device.type, "cuda")
        finally:
            torch.backends.cuda.matmul.fp32_precision = previous_matmul
            torch.backends.cudnn.conv.fp32_precision = previous_conv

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

    def test_fixed_comparison_indices_preserve_order_and_require_paired_coverage(self):
        rows = {row["index"]: row for row in self.valid_rows()}
        path = self.root / "fixed.json"
        path.write_text("[3, 0, 7]")
        self.assertEqual(fixed_indices({"cnn": rows, "vit": rows}, path), [3, 0, 7])
        for value in ([], [0, 0], [True], [1.0], [8], {"indices": [1]}):
            path.write_text(json.dumps(value))
            with self.subTest(value=value), self.assertRaises(ValueError):
                fixed_indices({"cnn": rows, "vit": rows}, path)
        path.write_text("[3, 0, 7]")
        with self.assertRaisesRegex(ValueError, "exactly the same"):
            fixed_indices({"cnn": rows, "vit": {0: rows[0]}}, path)
        path.write_text("[0]")
        with self.assertRaisesRegex(ValueError, "exactly the same"):
            fixed_indices({"cnn": rows, "vit": {0: rows[0]}}, path)

    def test_predictions_reject_shifted_labels_indices_and_invalid_scores(self):
        self.write_predictions(self.valid_rows())
        rows = load_predictions(self.csv, self.labels)
        self.assertEqual(len(rows), 8)
        for key, value, error in [("target", 0, "target conflicts"),
                                  ("source_label", 285, "source_label conflicts"),
                                  ("index", 80, "outside"), ("cat_score", float("nan"), "finite"),
                                  ("prediction", 1, "outside the narrow")]:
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

    def test_float32_softmax_rounding_does_not_change_raw_logit_decision(self):
        # The positive logit wins, although both stored float32 softmax values
        # round to 0.5. Testing only score > 0.5 would incorrectly reject this.
        logits = torch.tensor([[0.0, 1e-8]], dtype=torch.float32)
        self.assertEqual(int(logits.argmax(1)[0]), 1)
        score = float(logits.softmax(1)[0, 1])
        self.assertEqual(score, 0.5)
        rows = self.valid_rows()
        rows[0].update(prediction=1, cat_score=score)
        self.write_predictions(rows)
        loaded = load_predictions(self.csv, self.labels)
        self.assertTrue(loaded[0]["csv_softmax_boundary_case"])
        self.assertTrue(loaded[0]["csv_score_prediction_rounding_mismatch"])
        self.assertEqual(int(torch.zeros(1, 2).argmax(1)[0]), 0)
        cases = [(float(np.nextafter(np.float32(SOFTMAX_BOUNDARY_UPPER), np.float32(np.inf))), 0),
                 (float(np.nextafter(np.float32(SOFTMAX_BOUNDARY_LOWER), np.float32(-np.inf))), 1),
                 (.9, 0), (.1, 1)]
        for bad_score, bad_prediction in cases:
            with self.subTest(score=bad_score):
                rows[0].update(prediction=bad_prediction, cat_score=bad_score)
                self.write_predictions(rows)
                with self.assertRaisesRegex(ValueError, "outside the narrow"):
                    load_predictions(self.csv, self.labels)

    def test_both_models_explain_actual_cache_pixels_and_cross_domain_contract(self):
        checkpoints, prediction_paths = {}, {}
        for name, seed in (("cnn", 3), ("vit", 4)):
            torch.manual_seed(seed)
            model = make_model(name).eval()
            if name == "cnn":
                # A collapsed constant head is useful here: raw argmax is cat,
                # but P(cat) rounds to 0.5 and Grad-CAM must be explicitly zero.
                with torch.no_grad():
                    model.classifier[-1].weight.zero_()
                    model.classifier[-1].bias.copy_(torch.tensor([0.0, 1e-8]))
            checkpoint = self.root / (name + ".pt")
            torch.save({"model_config": {"name": name, "image_size": 128},
                        "model_state_dict": model.state_dict(), "class_to_idx": CLASS_TO_IDX,
                        "epoch": 0}, checkpoint)
            checkpoints[name] = checkpoint
            with torch.inference_mode():
                logits = model(tensor_from_cache(self.images, list(range(8))))
                scores = logits.softmax(1)[:, 1].numpy()
                raw_predictions = logits.argmax(1).numpy()
            rows = [{"index": i, "target": int(self.labels[i] in CAT_SOURCE_LABELS),
                     "prediction": int(raw_predictions[i]), "cat_score": float(score),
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
        self.assertEqual(result["equivalence"]["csv_boundary_cases"]["cnn"]["count"], 8)
        self.assertEqual(result["equivalence"]["csv_boundary_cases"]["cnn"]["score_prediction_mismatch_count"], 8)
        for row in result["selected_examples"]:
            self.assertTrue(row["cnn_gradcam_all_zero"])
            self.assertTrue(row["cnn_csv_softmax_boundary_case"])
            self.assertEqual(row["cnn_live_prediction"], 1)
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
        # This deliberately collapsed head has unequal raw logits while its
        # float32 softmax rounds to a tie. Cross-domain decisions use raw logits.
        self.assertEqual(confusion, [[0, 4], [0, 4]])
        for name, path in checkpoints.items():
            self.assertEqual(sha256(path), hashes[name])
        # The narrow band permits CSV parsing, but replay must resolve the
        # actual raw-logit winner rather than accepting an arbitrary label.
        corrupted = []
        with prediction_paths["cnn"].open(newline="") as handle:
            corrupted = list(csv.DictReader(handle))
        corrupted[0]["prediction"] = 0
        self.write_predictions(corrupted, prediction_paths["cnn"])
        inconsistent_command = command.copy()
        inconsistent_command[inconsistent_command.index("--output") + 1] = str(self.root / "inconsistent")
        inconsistent_command[inconsistent_command.index("--examples") + 1] = "8"
        inconsistent = subprocess.run(inconsistent_command, cwd=repo, text=True, capture_output=True, timeout=90)
        self.assertNotEqual(inconsistent.returncode, 0)
        self.assertIn("Saved prediction disagrees with replayed raw-logit argmax", inconsistent.stderr)
        again = subprocess.run(command, cwd=repo, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("Refusing to overwrite", again.stderr)


if __name__ == "__main__":
    unittest.main()
