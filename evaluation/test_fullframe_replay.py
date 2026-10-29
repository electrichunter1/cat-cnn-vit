"""Synthetic live/saved decision comparison; no trained model or GPU work."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from evaluation.replay_imagenet_scale_results import compare_live_predictions
from evaluation.verify_imagenet_scale_results import EXPECTED_PAIRS, validate_replay_inventory
from evaluation import replay_imagenet_scale_results as producer
from evaluation import verify_imagenet_scale_results as consumer


class FullFrameReplayTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([281, 0, 282])
        self.saved = {i: {"target": t, "prediction": p, "cat_score": s}
                      for i, (t, p, s) in enumerate([(1, 1, .5), (0, 0, .2), (1, 1, .8)])}
        self.live = {"row": np.arange(3), "target": np.array([1, 0, 1]),
                     "prediction": np.array([1, 0, 1]), "cat_score": np.array([.5, .2, .8])}

    def test_raw_logit_decision_is_preserved_at_rounded_softmax_boundary(self):
        result = compare_live_predictions(self.saved, self.live, self.labels)
        self.assertTrue(result["passed"])
        self.assertEqual(result["prediction_disagreements"], 0)
        self.assertEqual(result["rows"], 3)

    def test_decision_or_score_change_cannot_pass(self):
        self.live["prediction"][0] = 0
        result = compare_live_predictions(self.saved, self.live, self.labels)
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_disagreement_indices"], [0])
        self.live["prediction"][0] = 1
        self.live["cat_score"][1] += .001
        self.assertFalse(compare_live_predictions(self.saved, self.live, self.labels)["passed"])

    def test_missing_shifted_malformed_or_nonfinite_live_arrays_fail(self):
        for key, value in (("row", np.array([1, 0, 2])), ("target", np.array([0, 0, 1])),
                           ("prediction", np.array([.5, 0, 1])), ("cat_score", np.array([np.nan, .2, .8])),
                           ("cat_score", np.array([1.1, .2, .8])), ("row", np.arange(2))):
            live = dict(self.live); live[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                compare_live_predictions(self.saved, live, self.labels)
        with self.assertRaises(ValueError):
            compare_live_predictions({0: self.saved[0]}, self.live, self.labels)

    def test_unfinished_eight_entry_producer_cannot_certify_final(self):
        receipt = {"schema_version": "prediction_replay_v1", "passed": False, "complete": False,
                   "runs": [{"model": m, "training_images": n, "passed": True} for m, n in sorted(EXPECTED_PAIRS)]}
        with self.assertRaisesRegex(ValueError, "postflight"):
            validate_replay_inventory(receipt)
        self.assertEqual(len(validate_replay_inventory(receipt, allow_incomplete=True)), 8)
        receipt.update(passed=True, complete=True)
        self.assertEqual(len(validate_replay_inventory(receipt)), 8)
        receipt["runs"].pop()
        with self.assertRaisesRegex(ValueError, "all eight"):
            validate_replay_inventory(receipt)
        receipt["runs"].append(receipt["runs"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_replay_inventory(receipt)

    def test_consumer_rejects_partial_envelope_even_if_entry_checks_would_pass(self):
        receipt = {"schema_version": "prediction_replay_v1", "passed": False, "complete": False,
                   "runs": [{"model": m, "training_images": n, "passed": True} for m, n in sorted(EXPECTED_PAIRS)]}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "replay.json"
            path.write_text(json.dumps(receipt))
            folders = {(m, n): Path(temporary) / f"{m}_{n}" for m, n in EXPECTED_PAIRS}
            with patch.object(consumer, "load_approved_protocol", return_value=({"dataset": consumer.FULL_DATASET, "revision": consumer.FULL_REVISION}, "a" * 64)), \
                 patch.object(consumer, "discover_runs", return_value=folders), \
                 patch.object(consumer, "verify_data", return_value={"receipt": {}}), \
                 patch.object(consumer, "verify_run", side_effect=lambda *a: {"orders": ["same"]}) as check:
                with self.assertRaisesRegex(ValueError, "postflight"):
                    consumer.verify_experiment(Path(temporary), Path(temporary), path, replay_path=path)
                check.assert_not_called()
                receipt.update(passed=True, complete=True)
                path.write_text(json.dumps(receipt))
                self.assertTrue(consumer.verify_experiment(Path(temporary), Path(temporary), path, replay_path=path)["passed"])

    def finalization_fixture(self, folder):
        folders = {}
        for model, size in EXPECTED_PAIRS:
            run = folder / f"{model}_{size}"; run.mkdir()
            folders[model, size] = run
            for name in ("config.json", "history.jsonl", "result.json", "best.pt", "last.pt", "test-predictions.csv"):
                (run / name).write_text("unchanged fixture bytes")
        report = {"schema_version": "prediction_replay_v1", "passed": False, "complete": False,
                  "runs": [{"model": m, "training_images": n, "passed": True} for m, n in sorted(EXPECTED_PAIRS)]}
        output, protocol = folder / "replay.json", folder / "protocol.json"
        output.write_text(json.dumps(report)); protocol.write_text("{}")
        return folders, report, output, protocol, producer.run_artifact_hashes(folders)

    def test_postflight_failure_after_eighth_entry_cannot_publish_final_flags(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            folders, report, output, protocol, snapshot = self.finalization_fixture(folder)
            source = {"code_sha256": {"source.py": "a" * 64}}
            with patch.object(producer, "executable_source_receipt", return_value=source), \
                 patch.object(producer, "load_protocol", side_effect=ValueError("postflight cache changed")):
                with self.assertRaisesRegex(ValueError, "postflight"):
                    producer.finalize_replay(report, folders, snapshot, protocol, producer.sha256(protocol), folder, source, output)
            persisted = json.loads(output.read_text())
            self.assertEqual(len(persisted["runs"]), 8)
            self.assertFalse(persisted["passed"])
            self.assertFalse(persisted["complete"])

    def test_mutation_of_earlier_run_artifact_prevents_final_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            folders, report, output, protocol, snapshot = self.finalization_fixture(folder)
            (folders["cnn", 1000] / "history.jsonl").write_text("changed after earlier replay")
            source = {"code_sha256": {"source.py": "a" * 64}}
            with patch.object(producer, "executable_source_receipt", return_value=source), patch.object(producer, "load_protocol"):
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    producer.finalize_replay(report, folders, snapshot, protocol, producer.sha256(protocol), folder, source, output)
            self.assertFalse(json.loads(output.read_text())["complete"])


class ReplayRawLogitGuardTests(unittest.TestCase):
    class Fixed(torch.nn.Module):
        def __init__(self, output):
            super().__init__()
            self.output = output
        def forward(self, inputs):
            return self.output

    def test_infinite_logits_with_finite_probabilities_fail_before_loss(self):
        raw = torch.tensor([[float("-inf"), 0.], [0., float("-inf")]])
        targets = torch.tensor([1, 0])
        self.assertTrue(bool(torch.isfinite(raw.softmax(1)).all()))
        self.assertEqual(float(torch.nn.functional.cross_entropy(raw, targets)), 0.)
        model = self.Fixed(raw)
        with patch("torch.nn.functional.cross_entropy") as loss:
            with self.assertRaisesRegex(ValueError, "finite before scoring"):
                with producer.replay_logit_guard(model):
                    loss(model(torch.zeros(2, 3)), targets)
            loss.assert_not_called()
        self.assertFalse(model._forward_hooks)

    def test_nan_infinity_wrong_shape_and_wrong_dtype_cannot_pass(self):
        for raw in (torch.full((2, 2), float("nan")), torch.full((2, 2), float("inf")),
                    torch.zeros(2), torch.zeros(2, 1), torch.zeros(2, 3), torch.zeros(1, 2),
                    torch.zeros(2, 2, dtype=torch.float64), [[0., 1.], [1., 0.]]):
            model = self.Fixed(raw)
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                with producer.replay_logit_guard(model):
                    model(torch.zeros(2, 3))
            self.assertFalse(model._forward_hooks)

    def test_valid_logits_are_unchanged_and_each_batch_is_counted(self):
        raw = torch.tensor([[0., 1.], [1., 0.]])
        model = self.Fixed(raw)
        with producer.replay_logit_guard(model) as validation:
            self.assertIs(model(torch.zeros(2, 3)), raw)
            self.assertIs(model(torch.zeros(2, 3)), raw)
        self.assertEqual(validation["batches_checked"], 2)
        self.assertTrue(validation["all_finite"])
        self.assertFalse(model._forward_hooks)

    def test_no_forward_cannot_claim_a_validated_replay(self):
        model = self.Fixed(torch.zeros(2, 2))
        with self.assertRaisesRegex(ValueError, "at least one"):
            with producer.replay_logit_guard(model):
                pass
        self.assertFalse(model._forward_hooks)


if __name__ == "__main__":
    unittest.main()
