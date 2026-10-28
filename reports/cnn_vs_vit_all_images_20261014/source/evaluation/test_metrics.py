"""Small checks of the metric math, including the imbalanced-test-set baseline.

Run with: .venv/bin/python -m unittest evaluation.test_metrics
"""

import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluation.metrics import binary_roc_auc
from training.train import classification_metrics, run_epoch


class MetricTests(unittest.TestCase):
    def test_auc_known_examples(self):
        self.assertEqual(binary_roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertEqual(binary_roc_auc([0, 1], [0, 1]), 1.0)
        self.assertEqual(binary_roc_auc([0, 1], [1, 0]), 0.0)
        self.assertEqual(binary_roc_auc([0, 1, 1], [0.5, 0.5, 0.5]), 0.5)

    def test_auc_matches_direct_positive_negative_comparisons(self):
        # Independent slow definition catches rank direction and partial tie bugs.
        generator = np.random.default_rng(42)
        for _ in range(50):
            targets = np.array([0] * 7 + [1] * 13)
            scores = generator.integers(0, 5, size=len(targets))
            differences = scores[targets == 1, None] - scores[targets == 0]
            expected = ((differences > 0) + 0.5 * (differences == 0)).mean()
            self.assertAlmostEqual(binary_roc_auc(targets, scores), expected)

    def test_auc_undefined_or_invalid_inputs(self):
        self.assertIsNone(binary_roc_auc([1, 1], [0.1, 0.9]))
        self.assertIsNone(binary_roc_auc([], []))
        for targets, scores in (([0, 1], [0.2]), ([0, 2], [0.2, 0.3]),
                                ([0, 1], [float("nan"), 1]), ([[0, 1]], [[0.2, 0.3]])):
            with self.assertRaises(ValueError):
                binary_roc_auc(targets, scores)

    def test_confusion_metrics(self):
        metrics = classification_metrics(torch.tensor([[3, 1], [2, 4]]))
        self.assertAlmostEqual(metrics["accuracy"], 0.7)
        self.assertAlmostEqual(metrics["cat_f1"], 8 / 11)
        self.assertAlmostEqual(metrics["macro_f1"], (8 / 11 + 6 / 9) / 2)
        self.assertAlmostEqual(metrics["balanced_accuracy"], (3 / 4 + 4 / 6) / 2)

    def test_always_cat_baseline(self):
        metrics = classification_metrics(torch.tensor([[0, 194], [0, 1038]]))
        self.assertAlmostEqual(metrics["accuracy"], 1038 / 1232)
        self.assertAlmostEqual(metrics["cat_f1"], 2076 / 2270)
        self.assertEqual(metrics["balanced_accuracy"], 0.5)
        self.assertEqual(metrics["not_cat_f1"], 0)

    def test_evaluation_loop_saves_scores_without_updating_weights(self):
        # Treat tiny two-column inputs as logits so expected scores are known.
        # An uneven final batch also checks that counts are not averaged by batch.
        model = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
        before = model.weight.detach().clone()
        logits = torch.log(torch.tensor([[0.9, 0.1], [0.6, 0.4], [0.65, 0.35], [0.2, 0.8]]))
        loader = DataLoader(TensorDataset(logits, torch.tensor([0, 0, 1, 1])), batch_size=3)
        predictions = []
        metrics = run_epoch(model, loader, torch.device("cpu"), predictions=predictions)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [1, 1]])
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["roc_auc"], 0.75)
        self.assertEqual([row["target"] for row in predictions], [0, 0, 1, 1])
        self.assertTrue(torch.equal(before, model.weight))
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
