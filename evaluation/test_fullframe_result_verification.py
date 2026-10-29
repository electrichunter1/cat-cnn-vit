"""Small CPU fixtures for fail-closed reporting; no ImageNet corpus or GPU work."""
import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data.full_frame import full_frame_spec
from models.execution import EXACT_GELU
from evaluation import verify_imagenet_scale_results as runs
from evaluation import verify_cross_domain_results as cross


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def protocol(full=True):
    return {"approved_for_full_training": True, "approved_train_sizes": list(runs.SIZES),
            "dataset": runs.FULL_DATASET if full else runs.DATASET, "revision": runs.FULL_REVISION if full else runs.REVISION,
            "seed": 42, "sizes": list(runs.SIZES), "models": list(runs.MODELS), "input_size": 128,
            "cat_classes": list(runs.CAT_CLASSES), "batch_size": 256, "epochs": 10, "minimum_optimizer_steps": 500,
            "cache_audit_sha256": "0" * 64, "identity_audit_sha256": "1" * 64, "indices_sha256": "2" * 64,
            **({"input_preprocessing": "letterbox", "preprocessing_spec": full_frame_spec(), "execution_semantics": EXACT_GELU} if full else {})}


def metric_record(images, cats):
    result = runs.confusion_metrics(images - cats, 0, 0, cats)
    result.update(images=images, cat_count=cats, negative_count=images - cats, roc_auc=1., loss=0.)
    return result


def history_fixture():
    p = protocol()
    looks = [13, 25, 38, 50, 63, 75, 88, 100, 113, 125]
    config = {"protocol": p, "training_images": 1000, "epochs": 125, "selection_milestones": looks,
              "optimizer_updates_planned": 500, "unique_image_presentations_planned": 125000}
    history = []
    for epoch in range(1, 126):
        train = metric_record(1000, 5)
        train.update(coverage_complete=True, unique_ids_visited=1000, optimizer_steps=4, batches_presented=4,
                     visited_id_order_sha256=f"{epoch:064x}")
        history.append({"epoch": epoch, "train": train, "selection_eligible": epoch in looks,
                        "peak_gpu_allocated_gib": 1., "validation": metric_record(2000, 1000) if epoch in looks or epoch == 10 else None})
    result = {"selected_epoch": 13, "selection_looks": 10, "optimizer_updates": 500, "image_presentations": 125000}
    return config, result, history


class RunVerificationTests(unittest.TestCase):
    def test_all_displayed_metrics_are_independently_checked(self):
        actual = runs.recompute([0, 0, 1, 1], [0, 1, 0, 1], [.1, .8, .2, .9])
        self.assertEqual(actual["roc_auc"], .75)
        for key in ("accuracy", "balanced_accuracy", "cat_precision", "cat_recall", "not_cat_recall", "cat_f1", "not_cat_f1", "macro_f1"):
            self.assertEqual(actual[key], .5)
            wrong = copy.deepcopy(actual)
            wrong[key] = .6
            with self.subTest(metric=key), self.assertRaisesRegex(ValueError, key):
                runs.compare_metrics(actual, wrong)

    def test_invalid_scores_targets_and_decisions_are_rejected(self):
        for score in (float("nan"), float("inf"), -.01, 1.01):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "probabilities"):
                runs.recompute([0, 1], [0, 1], [.1, score])
        for target, predicted in (([0, 2], [0, 1]), ([0, 1], [0, 2])):
            with self.assertRaisesRegex(ValueError, "binary"):
                runs.recompute(target, predicted, [.1, .9])
        with self.assertRaisesRegex(ValueError, "raw-argmax"):
            runs.recompute([0, 1], [0, 0], [.1, .9])

    def test_narrow_float32_rounding_boundary_is_explicitly_flagged(self):
        _, _, _, receipt = runs.validate_predictions([0, 1], [1, 1], [.5, .9])
        self.assertEqual(receipt["rounding_ambiguous_decision_rows"], [0])
        with self.assertRaisesRegex(ValueError, "raw-argmax"):
            runs.validate_predictions([0, 1], [1, 1], [.49999, .9])

    def test_empty_missing_duplicate_and_wrong_seed_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "all eight"):
                runs.discover_runs(root)
            folder = root / "one"
            folder.mkdir()
            config = {"model": "cnn", "training_images": 1000, "protocol": {"seed": 42}}
            write_json(folder / "config.json", config)
            with self.assertRaisesRegex(ValueError, "all eight"):
                runs.discover_runs(root)
            self.assertEqual(len(runs.discover_runs(root, True)), 1)
            other = root / "duplicate"
            other.mkdir()
            write_json(other / "config.json", config)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                runs.discover_runs(root, True)
            config["protocol"]["seed"] = 7
            write_json(other / "config.json", config)
            with self.assertRaisesRegex(ValueError, "seed"):
                runs.discover_runs(root, True)

    def test_protocol_approval_source_and_execution_substitution(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            p = protocol()
            write_json(path, p)
            self.assertEqual(runs.load_approved_protocol(path)[1], runs.sha256(path))
            for field, value, error in (("approved_for_full_training", False, "approved"), ("revision", "wrong", "dataset/revision"),
                                         ("execution_semantics", None, "execution"), ("input_preprocessing", "crop", "letterbox")):
                wrong = copy.deepcopy(p)
                wrong[field] = value
                write_json(path, wrong)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                    runs.load_approved_protocol(path)

    def test_historical_results_cannot_pass_as_fullframe(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            write_json(folder / "config.json", {"protocol": protocol(False), "protocol_sha256": "a" * 64})
            write_json(folder / "result.json", {})
            with self.assertRaisesRegex(ValueError, "protocol/hash"):
                runs.verify_run(folder, protocol(), "b" * 64, {})

    def test_cache_audit_hash_and_dataset_are_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            cache = data / "cache"
            cache.mkdir()
            write_json(cache / "cache-audit.json", {"dataset": runs.DATASET, "revision": runs.REVISION})
            write_json(cache / "identity-audit.json", {})
            (cache / "frozen-indices.npz").write_bytes(b"fixture")
            p = protocol()
            with self.assertRaisesRegex(ValueError, "hash differs"):
                runs.verify_data(data, p)
            for key, name in (("cache_audit_sha256", "cache-audit.json"), ("identity_audit_sha256", "identity-audit.json"), ("indices_sha256", "frozen-indices.npz")):
                p[key] = runs.sha256(cache / name)
            with self.assertRaisesRegex(ValueError, "dataset/revision"):
                runs.verify_data(data, p)

    def test_receipt_cannot_substitute_a_benchmark_file_with_same_basename(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            (data / "cache").mkdir()
            (data / "benchmark").mkdir()
            path = data / "benchmark/train-images.npy"
            np.save(path, np.zeros((4, 3, 128, 128), dtype=np.uint8))
            record = {"path": "benchmark/train-images.npy", "sha256": runs.sha256(path), "bytes": path.stat().st_size}
            with self.assertRaisesRegex(ValueError, "canonical"):
                runs.verify_cache_record(data, "train", record)
            canonical = data / "cache/train-images.npy"
            canonical.write_bytes(path.read_bytes())
            record["path"] = "cache/train-images.npy"
            self.assertEqual(runs.verify_cache_record(data, "train", record)[0], "train-images.npy")

    def test_canonical_image_header_requires_uint8_nchw_128(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "images.npy"
            np.save(path, np.zeros((4, 3, 128, 128), dtype=np.uint8))
            runs.verify_image_array(path, 4)
            for value in (np.zeros((4, 3, 128, 128), dtype=np.float32), np.zeros((4, 128, 128, 3), dtype=np.uint8)):
                np.save(path, value)
                with self.assertRaisesRegex(ValueError, "shape/dtype"):
                    runs.verify_image_array(path, 4)

    def test_history_requires_coverage_ten_looks_earliest_tie_and_totals(self):
        config, result, history = history_fixture()
        self.assertEqual(runs.verify_history(config, result, history)["updates"], 500)
        cases = []
        cases.append((config, result, history[:-1], "history"))
        wrong = copy.deepcopy(history)
        wrong[0]["train"]["optimizer_steps"] = 3
        cases.append((config, result, wrong, "coverage/update"))
        cases.append((config, {**result, "image_presentations": 124000}, history, "totals"))
        cases.append((config, {**result, "selected_epoch": 25}, history, "earliest-tie"))
        wrong = copy.deepcopy(history)
        wrong[9]["selection_eligible"] = True
        cases.append((config, result, wrong, "eligibility"))
        wrong = copy.deepcopy(history)
        wrong[12]["validation"]["cat_f1"] = .5
        cases.append((config, result, wrong, "cat_f1"))
        for c, r, h, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                runs.verify_history(c, r, h)

    def test_actual_checkpoint_tensors_and_optimizer_counters(self):
        model = torch.nn.Linear(2, 2)
        config = {"model": "cnn", "torch": "fixture", "protocol": protocol()}
        saved = {"training_config": config, "epoch": 10, "class_to_idx": {"not_cat": 0, "cat": 1},
                 "model_config": {"name": "cnn", "image_size": 128}, "model_state_dict": model.state_dict(),
                 "preprocessing": "letterbox", "preprocessing_spec": full_frame_spec(), "execution_semantics": EXACT_GELU,
                 "optimizer_state_dict": {"param_groups": [{"params": [0, 1]}], "state": {
                     i: {"step": torch.tensor(10.), "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
                     for i, p in enumerate(model.parameters())}}}
        factory = lambda *_: torch.nn.Linear(2, 2)
        self.assertEqual(runs.validate_checkpoint(saved, config, 10, optimizer_updates=10, model_factory=factory), 2)
        wrong = copy.deepcopy(saved)
        wrong["optimizer_state_dict"]["state"][0]["step"] = torch.tensor(9.)
        with self.assertRaisesRegex(ValueError, "step counter"):
            runs.validate_checkpoint(wrong, config, 10, optimizer_updates=10, model_factory=factory)
        wrong = copy.deepcopy(saved)
        wrong["model_state_dict"]["weight"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            runs.validate_checkpoint(wrong, config, 10, model_factory=factory)
        wrong = copy.deepcopy(saved)
        wrong.pop("preprocessing")
        with self.assertRaisesRegex(ValueError, "letterbox"):
            runs.validate_checkpoint(wrong, config, 10, model_factory=factory)

    def test_progress_never_claims_complete_even_with_eight_available_checks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = write_json(root / "protocol.json", protocol())
            for m, n in runs.EXPECTED_PAIRS:
                folder = root / f"{m}_{n}"
                folder.mkdir()
                write_json(folder / "config.json", {"model": m, "training_images": n, "protocol": {"seed": 42}})
                write_json(folder / "result.json", {})
            with patch.object(runs, "verify_data", return_value={"receipt": {}}), patch.object(runs, "verify_run", side_effect=lambda *a: {"available_checks_passed": True, "orders": ["same"]}):
                result = runs.verify_experiment(root, root, path, allow_incomplete=True)
            self.assertEqual(result["completed_runs_verified"], 8)
            self.assertFalse(result["passed"])
            self.assertFalse(result["complete"])

    def test_replay_receipt_rejects_stale_hash_and_ambiguous_decisions(self):
        binding = {"checkpoint_sha256": "a" * 64, "predictions_sha256": "b" * 64, "rows": 4}
        receipt = {**binding, "passed": True, "device": "cuda", "decision_rule": "raw_logit_argmax",
                   "all_rows_in_order": True, "prediction_disagreements": 0, "max_score_abs_error": 0., "execution_semantics": EXACT_GELU,
                   "batch_size": 2, "raw_logit_validation": {"all_finite": True, "dtype": "float32", "shape": "[batch,2]",
                                                            "validation_point": "before loss, softmax and argmax", "batches_checked": 2}}
        runs.verify_replay_receipt(receipt, binding, execution_semantics=EXACT_GELU)
        for field, value in (("predictions_sha256", "c" * 64), ("prediction_disagreements", 1), ("max_score_abs_error", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                runs.verify_replay_receipt({**receipt, field: value}, binding, execution_semantics=EXACT_GELU)

    def test_raw_logit_proof_requires_valid_semantics_and_exact_batch_coverage(self):
        binding = {"rows": 50000, "batch_size": 256}
        proof = {"all_finite": True, "dtype": "float32", "shape": "[batch,2]",
                 "validation_point": "before loss, softmax and argmax", "batches_checked": 196}
        receipt = {**binding, "passed": True, "device": "cuda", "decision_rule": "raw_logit_argmax",
                   "all_rows_in_order": True, "prediction_disagreements": 0, "max_score_abs_error": 0.,
                   "execution_semantics": EXACT_GELU, "raw_logit_validation": proof}
        runs.verify_replay_receipt(receipt, binding, execution_semantics=EXACT_GELU)
        invalid_proofs = [None, False, "true", {}, {**proof, "all_finite": False}, {**proof, "all_finite": 1},
                          *({**proof, "batches_checked": count} for count in (0, 195, 197, 196., True, float("nan"))),
                          {**proof, "dtype": "float16"}, {**proof, "shape": [256, 2]},
                          {**proof, "validation_point": "after softmax"}]
        for invalid in invalid_proofs:
            with self.subTest(proof=invalid), self.assertRaisesRegex(ValueError, "raw-logit proof"):
                runs.verify_replay_receipt({**receipt, "raw_logit_validation": invalid}, binding, execution_semantics=EXACT_GELU)
        for invalid in (0, -1, 256., True, float("nan"), "256"):
            with self.subTest(batch=invalid), self.assertRaises(ValueError):
                runs.verify_replay_receipt({**receipt, "batch_size": invalid}, {"rows": 50000}, execution_semantics=EXACT_GELU)
        # A valid different matrix replay batch cannot substitute for protocol256.
        changed = {**receipt, "batch_size": 128, "raw_logit_validation": {**proof, "batches_checked": 391}}
        runs.verify_replay_receipt(changed, {"rows": 50000}, execution_semantics=EXACT_GELU)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            runs.verify_replay_receipt(changed, binding, execution_semantics=EXACT_GELU)

    def test_fullframe_source_receipt_cannot_omit_a_tracked_helper(self):
        names = {"training/imagenet_scale.py", "data/imagenet128.py", "models/cat_CNN.py", "models/cat_ViT.py",
                 "data/full_frame.py", "models/execution.py"}
        expected = names | {"data/imported_helper.py"}
        config = {"protocol": protocol(), "code_commit": "a" * 40, "tracked_executable_source_clean": True,
                  "code_sha256": {name: "b" * 64 for name in names}}
        with patch.object(runs, "source_blob_sha256", return_value="b" * 64), patch.object(runs, "source_tree_executables", return_value=expected):
            with self.assertRaisesRegex(ValueError, "exact recorded executable tree"):
                runs.verify_source_receipt(config)
            config["code_sha256"]["data/imported_helper.py"] = "b" * 64
            self.assertEqual(runs.verify_source_receipt(config), 7)

    def test_nonhistorical_cli_cannot_implicitly_use_old_paths(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runs.main(["--runs", "new-fullframe-runs"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cross.main(["--report", "new-fullframe-report"])


class MatrixVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.manifest = {"schema_version": "paired_preprocessing_matrix_v1", "inputs": {}, "checkpoints": {}, "cells": []}
        self.ids = np.array(["source0", "source1", "source2", "source3"])
        self.labels = np.array([0, 281, 0, 282])
        self.checkpoints = {}
        for name in cross.INPUT_TYPES:
            refs = {}
            for kind, value in (("images", np.full((4, 3, 128, 128), name == "full_frame", dtype=np.uint8)), ("labels", self.labels), ("source_ids", self.ids)):
                path = self.base / f"{name}-{kind}.npy"
                np.save(path, value)
                refs[kind] = self.ref(path)
            p = protocol(name == "full_frame")
            audit = {"dataset": p["dataset"], "revision": p["revision"],
                     "splits": {"validation": {"rows": 4, "all_images_decoded": True, "every_source_box_is_entire_oriented_photograph": True,
                         "cache_files": [{"path": refs[k]["path"], "bytes": (self.base / refs[k]["path"]).stat().st_size, "sha256": refs[k]["sha256"]} for k in ("images", "labels")]}}}
            if name == "full_frame":
                audit.update(input_preprocessing="letterbox", preprocessing_spec=full_frame_spec())
            refs["cache_audit"] = self.json_ref(f"{name}-audit.json", audit)
            derivation = {"dataset": p["dataset"], "revision": p["revision"], "split": "validation", "rows": 4,
                          "cache_audit_sha256": refs["cache_audit"]["sha256"], "source_ids_sha256": refs["source_ids"]["sha256"],
                          "source_labels_sha256": refs["labels"]["sha256"], "all_rows_verified": True, "method": "tiny exact source-ID fixture"}
            refs["source_identity_receipt"] = self.json_ref(f"{name}-identity.json", derivation)
            self.manifest["inputs"][name] = refs
            p["cache_audit_sha256"] = refs["cache_audit"]["sha256"]
            protocol_ref = self.json_ref(f"{name}-protocol.json", p)
            for model in ("cnn", "vit"):
                config = {"protocol": p, "protocol_sha256": protocol_ref["sha256"], "model": model, "training_images": 1000000}
                config_ref = self.json_ref(f"{model}-{name}-config.json", config)
                checkpoint = {"epoch": 1, "execution_semantics": p.get("execution_semantics")}
                path = self.base / f"{model}-{name}.pt"
                torch.save(checkpoint, path)
                entry = {"checkpoint": self.ref(path), "config": config_ref, "protocol": protocol_ref}
                self.manifest["checkpoints"][f"{model}:{name}"] = entry
                self.checkpoints[f"{model}:{name}"] = (entry, p)
        for model, trained, tested in sorted(cross.EXPECTED_CELLS):
            entry, p = self.checkpoints[f"{model}:{trained}"]
            item = self.manifest["inputs"][tested]
            stem = f"{model}-{trained}-{tested}"
            path = self.base / f"{stem}.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["index", "source_identity", "source_label", "target", "prediction", "cat_score"])
                writer.writeheader()
                for i in range(4):
                    target = int(self.labels[i] in runs.CAT_CLASSES)
                    writer.writerow({"index": i, "source_identity": self.ids[i], "source_label": int(self.labels[i]), "target": target,
                                     "prediction": target, "cat_score": .9 if target else .1})
            bindings = {"model": model, "trained_on": trained, "tested_on": tested, "training_images": 1000000,
                        "checkpoint_sha256": entry["checkpoint"]["sha256"], "protocol_sha256": entry["protocol"]["sha256"],
                        "input_images_sha256": item["images"]["sha256"], "source_ids_sha256": item["source_ids"]["sha256"],
                        "source_labels_sha256": item["labels"]["sha256"], "rows": 4, "execution_semantics": p.get("execution_semantics")}
            prediction_ref = self.ref(path)
            replay = {**bindings, "predictions_sha256": prediction_ref["sha256"], "passed": True, "device": "cuda", "decision_rule": "raw_logit_argmax",
                      "all_rows_in_order": True, "prediction_disagreements": 0, "max_score_abs_error": 0., "batch_size": 2,
                      "raw_logit_validation": {"all_finite": True, "dtype": "float32", "shape": "[batch,2]",
                                               "validation_point": "before loss, softmax and argmax", "batches_checked": 2}}
            metrics = runs.recompute([0, 1, 0, 1], [0, 1, 0, 1], [.1, .9, .1, .9])
            metrics.update(images=4, cat_count=2, negative_count=2)
            self.manifest["cells"].append({**bindings, "cross_preprocessing_override": trained != tested, "predictions": prediction_ref,
                "metrics": self.json_ref(f"{stem}-metrics.json", metrics), "replay_receipt": self.json_ref(f"{stem}-replay.json", replay)})
        self.path = self.base / "matrix.json"

    def ref(self, path):
        return {"path": path.name, "sha256": runs.sha256(path)}

    def json_ref(self, name, value):
        return self.ref(write_json(self.base / name, value))

    def verify(self, progress=False):
        write_json(self.path, self.manifest)
        # Tensor/schema validation is separately tested above; no real CNN/ViT or inference is needed here.
        with patch.object(cross, "validate_checkpoint"):
            return cross.verify_matrix(self.path, expected_rows=4, allow_incomplete=progress)

    def test_all_eight_explicit_paired_cells_pass_artifact_checks(self):
        result = self.verify()
        self.assertTrue(result["passed"])
        self.assertEqual(result["matrix_cells_verified"], 8)

    def test_empty_missing_duplicate_and_progress_matrix(self):
        self.manifest["cells"] = []
        with self.assertRaisesRegex(ValueError, "all eight"):
            self.verify()
        result = self.verify(True)
        self.assertFalse(result["passed"])
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["missing_cells"]), 8)

    def test_duplicate_cell_rejected(self):
        self.manifest["cells"].append(copy.deepcopy(self.manifest["cells"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate matrix cell"):
            self.verify()

    def test_bad_metric_or_replay_hash_fails(self):
        cell = self.manifest["cells"][0]
        path = self.base / cell["metrics"]["path"]
        recorded = runs.read_json(path)
        recorded["cat_f1"] = .5
        cell["metrics"] = self.json_ref(path.name, recorded)
        with self.assertRaisesRegex(ValueError, "cat_f1"):
            self.verify()

    def test_source_id_pairing_and_historical_substitution_fail(self):
        item = self.manifest["inputs"]["full_frame"]
        path = self.base / item["source_ids"]["path"]
        np.save(path, np.array(["source0", "source1", "source2", "different-source"]))
        item["source_ids"] = self.ref(path)
        receipt_path = self.base / item["source_identity_receipt"]["path"]
        receipt = runs.read_json(receipt_path)
        receipt["source_ids_sha256"] = item["source_ids"]["sha256"]
        item["source_identity_receipt"] = self.json_ref(receipt_path.name, receipt)
        with self.assertRaisesRegex(ValueError, "not paired"):
            self.verify()
        audit_path = self.base / item["cache_audit"]["path"]
        audit = runs.read_json(audit_path)
        audit.update(dataset=runs.DATASET, revision=runs.REVISION)
        item["cache_audit"] = self.json_ref(audit_path.name, audit)
        with self.assertRaisesRegex(ValueError, "substitution"):
            self.verify()

    def test_replay_must_bind_actual_prediction_file(self):
        cell = self.manifest["cells"][0]
        path = self.base / cell["replay_receipt"]["path"]
        receipt = runs.read_json(path)
        receipt["predictions_sha256"] = "f" * 64
        cell["replay_receipt"] = self.json_ref(path.name, receipt)
        with self.assertRaisesRegex(ValueError, "predictions_sha256"):
            self.verify()


class ExplanationScalarCertificateTests(unittest.TestCase):
    def test_nonfinite_negative_or_excessive_scalar_metadata_cannot_pass(self):
        metadata = {"selected_examples": [{"cnn_saved_prediction": 1, "cnn_live_prediction": 1,
                                           "vit_saved_prediction": 0, "vit_live_prediction": 0,
                                           "cnn_score_abs_error": 0., "vit_score_abs_error": 1e-6}],
                    "equivalence": {"rollout_max_logit_abs_error": 1e-6}}
        cross.validate_explanation_scalars(metadata)
        for key in ("cnn_score_abs_error", "vit_score_abs_error", "rollout_max_logit_abs_error"):
            for invalid in (float("nan"), float("inf"), float("-inf"), -1., 2.01e-5, "nan"):
                modified = copy.deepcopy(metadata)
                target = modified["equivalence"] if key.startswith("rollout") else modified["selected_examples"][0]
                target[key] = invalid
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, "finite"):
                    cross.validate_explanation_scalars(modified)


if __name__ == "__main__":
    unittest.main()
