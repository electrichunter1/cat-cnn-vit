"""Tiny CPU fixtures for paired-matrix provenance and publication controls."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from evaluation import build_paired_preprocessing_matrix as builder


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class IdentityDerivationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.layout = {"train": 1, "validation": 2}

    def source_fixture(self, domain, *, source_ids=None, source_labels=None, cache_labels=None, cache_ids=None):
        folder = self.root / domain
        (folder / "data").mkdir(parents=True)
        (folder / "cache").mkdir()
        source_ids = source_ids or ["first.JPEG", "second.JPEG", "third.JPEG"]
        source_labels = source_labels or [281, 0, 282]
        cache_labels = source_labels if cache_labels is None else cache_labels
        tree = []
        for name, content in (("README.md", b"fixture"), ("LICENSE", b"")):
            (folder / name).write_bytes(content)
            tree.append({"type": "file", "path": name, "size": len(content),
                         "oid": hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()})
        train = folder / "data/train-00000-of-00001.parquet"
        train.write_bytes(b"train payload is never read for source-ID derivation")
        sources = [(train, None),
                   (folder / "data/validation-00000-of-00002.parquet", (0, 2)),
                   (folder / "data/validation-00001-of-00002.parquet", (2, 3))]
        for path, bounds in sources:
            if bounds is not None:
                start, stop = bounds
                table = pa.Table.from_pylist([{"image": {"bytes": b"must not decode image bytes", "path": source_ids[i]},
                                               "label": source_labels[i]} for i in range(start, stop)])
                pq.write_table(table, path)
            size = path.stat().st_size
            tree.append({"type": "file", "path": path.relative_to(folder).as_posix(), "size": size, "oid": "a" * 40,
                         "lfs": {"oid": builder.strict.sha256(path), "size": size}})
        receipts = [{"path": e["path"], "bytes": e["size"], "sha256": builder.strict.sha256(folder / e["path"]),
                     "source_git_blob": e["oid"], "source_lfs_sha256": e.get("lfs", {}).get("oid"), "verified": True} for e in tree]
        dataset, revision = builder.SOURCE_PINS[domain]
        builder.atomic_json(folder / "source-tree.json", tree)
        builder.atomic_json(folder / "download-provenance.json", {"dataset": dataset, "revision": revision,
                            "completed_at_utc": "fixture-complete", "files": receipts})
        np.save(folder / "cache/validation-images.npy", np.zeros((3, 3, 128, 128), dtype=np.uint8), allow_pickle=False)
        np.save(folder / "cache/validation-labels.npy", np.asarray(cache_labels, dtype=np.int64), allow_pickle=False)
        names = ["validation-images.npy", "validation-labels.npy"]
        if domain == "full_frame":
            np.save(folder / "cache/validation-source-identities.npy", np.asarray(cache_ids or source_ids, dtype="S128"), allow_pickle=False)
            names.append("validation-source-identities.npy")
        records = [{"path": f"cache/{name}", "sha256": builder.strict.sha256(folder / "cache" / name),
                    "bytes": (folder / "cache" / name).stat().st_size} for name in names]
        shards = [{"path": path.relative_to(folder).as_posix(), "sha256": builder.strict.sha256(path),
                   "global_start": bounds[0], "rows": bounds[1] - bounds[0]} for path, bounds in sources if bounds is not None]
        builder.atomic_json(folder / "cache/cache-audit.json", {"dataset": dataset, "revision": revision,
                            **({"source_tree_sha256": builder.strict.sha256(folder / "source-tree.json")} if domain == "full_frame" else {}),
                            "splits": {"validation": {"rows": 3, "all_images_decoded": True, "cache_files": records, "shards": shards}}})
        return folder

    def derive(self, domain, **kwargs):
        folder = self.source_fixture(domain, **kwargs)
        return builder.derive_source_identities(folder, domain, self.output, expected_rows=3, layout=self.layout)

    def test_ids_and_labels_are_derived_from_only_projected_verified_raw_columns(self):
        original = pq.ParquetFile
        projections = []

        class Projected:
            def __init__(self, *args, **kwargs):
                self.parquet = original(*args, **kwargs)
                self.metadata = self.parquet.metadata

            def iter_batches(self, **kwargs):
                projections.append(kwargs["columns"])
                return self.parquet.iter_batches(**kwargs)

            def close(self):
                self.parquet.close()

        crop = self.source_fixture("crop")
        with patch.object(builder.pq, "ParquetFile", side_effect=Projected):
            result = builder.derive_source_identities(crop, "crop", self.output, expected_rows=3, layout=self.layout)
        self.assertEqual(projections, [["image.path", "label"], ["image.path", "label"]])
        np.testing.assert_array_equal(result["ids"], np.array([b"first.JPEG", b"second.JPEG", b"third.JPEG"]))
        np.testing.assert_array_equal(result["labels"], [281, 0, 282])
        self.assertTrue((self.output / "crop-source-identities.npy").exists())
        receipt = builder.strict.read_json(self.output / "crop-source-identity-receipt.json")
        self.assertEqual(receipt["rows"], 3)
        self.assertEqual([r["rows"] for r in receipt["shards"]], [2, 1])
        self.assertEqual([r["global_start"] for r in receipt["shards"]], [0, 2])
        self.assertEqual(receipt["source_ids_sha256"], result["item"]["source_ids"]["sha256"])
        audit = builder.strict.read_json(crop / "cache/cache-audit.json")
        self.assertEqual([r["cache_audit_shard_join"] for r in receipt["shards"]], audit["splits"]["validation"]["shards"])

    def test_both_domains_pair_by_actual_filenames_and_labels(self):
        crop, full = self.derive("crop"), self.derive("full_frame")
        builder.require_paired_sources(crop, full)
        full["ids"] = full["ids"][[1, 0, 2]]
        with self.assertRaisesRegex(ValueError, "filenames, order and labels"):
            builder.require_paired_sources(crop, full)
        full["ids"] = crop["ids"].copy()
        full["labels"] = np.array([281, 1, 282])
        with self.assertRaisesRegex(ValueError, "filenames, order and labels"):
            builder.require_paired_sources(crop, full)

    def test_raw_source_labels_must_equal_actual_cache_labels(self):
        with self.assertRaisesRegex(ValueError, "Raw source labels/order"):
            self.derive("crop", cache_labels=[281, 1, 282])
        self.assertFalse((self.output / "crop-source-identity-receipt.json").exists())

    def test_full_frame_derived_ids_must_equal_audited_actual_id_array(self):
        with self.assertRaisesRegex(ValueError, "IDs/order differ"):
            self.derive("full_frame", cache_ids=["second.JPEG", "first.JPEG", "third.JPEG"])

    def test_duplicate_empty_nonascii_and_long_filename_identities_fail(self):
        for values in (["same", "same", "third"], ["", "second", "third"], ["café", "second", "third"], ["x" * 129, "second", "third"]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "identity|identities"):
                builder.ascii_identities(np.asarray(values), 3)

    def test_duplicate_raw_filenames_cannot_produce_a_receipt(self):
        with self.assertRaisesRegex(ValueError, "Duplicate source"):
            self.derive("crop", source_ids=["same", "same", "third"])

    def test_raw_parquet_checksum_is_verified_before_metadata_open(self):
        folder = self.source_fixture("crop")
        path = folder / "data/validation-00000-of-00002.parquet"
        content = bytearray(path.read_bytes())
        content[10] ^= 1
        path.write_bytes(content)
        with patch.object(builder.pq, "ParquetFile", side_effect=AssertionError("Unverified Parquet opened")):
            with self.assertRaisesRegex(ValueError, "Parquet checksum"):
                builder.derive_source_identities(folder, "crop", self.output, expected_rows=3, layout=self.layout)

    def test_completed_provenance_requires_exact_verified_coverage_and_pin(self):
        folder = self.source_fixture("crop")
        path = folder / "download-provenance.json"
        original = builder.strict.read_json(path)
        variants = []
        missing = copy.deepcopy(original); missing["files"].pop(); variants.append(missing)
        duplicate = copy.deepcopy(original); duplicate["files"][-1] = duplicate["files"][0]; variants.append(duplicate)
        unverified = copy.deepcopy(original); unverified["files"][2]["verified"] = False; variants.append(unverified)
        incomplete = copy.deepcopy(original); incomplete.pop("completed_at_utc"); variants.append(incomplete)
        wrong = copy.deepcopy(original); wrong["revision"] = "wrong"; variants.append(wrong)
        for value in variants:
            with self.subTest(value=value):
                builder.atomic_json(path, value)
                with self.assertRaises(ValueError):
                    builder.source_inventory(folder, "crop", layout=self.layout)

    def test_cache_file_substitution_is_not_blessed_by_raw_identity_receipt(self):
        folder = self.source_fixture("crop")
        path = folder / "cache/validation-labels.npy"
        np.save(path, np.array([281, 1, 282], dtype=np.int64), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "Audited cache bytes differ"):
            builder.derive_source_identities(folder, "crop", self.output, expected_rows=3, layout=self.layout)

    def test_changed_raw_filenames_and_rewritten_local_receipts_cannot_replace_approved_source(self):
        for domain in builder.DOMAINS:
            with self.subTest(domain=domain):
                folder = self.source_fixture(domain)
                audit_path = folder / "cache/cache-audit.json"
                unchanged = {str(path): builder.strict.sha256(path) for path in (audit_path, folder / "cache/validation-images.npy",
                                                                               folder / "cache/validation-labels.npy")}
                raw_path = folder / "data/validation-00000-of-00002.parquet"
                # Keep every image payload and label unchanged; substitute only
                # filenames, then make the untrusted local download records agree.
                table = pq.read_table(raw_path)
                rows = table.to_pylist()
                rows[0]["image"]["path"] = "replacement.JPEG"
                pq.write_table(pa.Table.from_pylist(rows), raw_path)
                tree_path, provenance_path = folder / "source-tree.json", folder / "download-provenance.json"
                tree = builder.strict.read_json(tree_path)
                provenance = builder.strict.read_json(provenance_path)
                source_path = raw_path.relative_to(folder).as_posix()
                replacement_hash, replacement_size = builder.strict.sha256(raw_path), raw_path.stat().st_size
                for entry in tree:
                    if entry["path"] == source_path:
                        entry.update(size=replacement_size, oid="b" * 40, lfs={"oid": replacement_hash, "size": replacement_size})
                for record in provenance["files"]:
                    if record["path"] == source_path:
                        record.update(bytes=replacement_size, sha256=replacement_hash, source_lfs_sha256=replacement_hash,
                                      source_git_blob="b" * 40)
                builder.atomic_json(tree_path, tree)
                builder.atomic_json(provenance_path, provenance)
                self.assertEqual({str(Path(path)): builder.strict.sha256(path) for path in unchanged}, unchanged)
                with patch.object(builder.pq, "ParquetFile", side_effect=AssertionError("Replacement raw source was opened")):
                    with self.assertRaisesRegex(ValueError, "cache.audit"):
                        builder.derive_source_identities(folder, domain, self.output, expected_rows=3, layout=self.layout)
                self.assertFalse((self.output / f"{domain}-source-identity-receipt.json").exists())

    def test_audit_shard_exact_coverage_digests_rows_and_offsets_are_required_before_open(self):
        folder = self.source_fixture("crop")
        audit_path = folder / "cache/cache-audit.json"
        original = builder.strict.read_json(audit_path)
        variants = []
        missing = copy.deepcopy(original); missing["splits"]["validation"]["shards"].pop(); variants.append(missing)
        duplicate = copy.deepcopy(original); duplicate["splits"]["validation"]["shards"][1] = duplicate["splits"]["validation"]["shards"][0]; variants.append(duplicate)
        for field, value in (("sha256", "0" * 64), ("global_start", 1), ("rows", True), ("rows", 4)):
            modified = copy.deepcopy(original)
            modified["splits"]["validation"]["shards"][0][field] = value
            variants.append(modified)
        for value in variants:
            with self.subTest(value=value):
                builder.atomic_json(audit_path, value)
                with patch.object(builder.pq, "ParquetFile", side_effect=AssertionError("Unjoined raw source was opened")):
                    with self.assertRaisesRegex(ValueError, "[Cc]ache.audit|approved cache.audit"):
                        builder.derive_source_identities(folder, "crop", self.output, expected_rows=3, layout=self.layout)

    def test_actual_metadata_rows_must_match_audit_even_when_audit_totals_are_contiguous(self):
        folder = self.source_fixture("crop")
        audit_path = folder / "cache/cache-audit.json"
        audit = builder.strict.read_json(audit_path)
        audit["splits"]["validation"]["shards"][0]["rows"] = 1
        audit["splits"]["validation"]["shards"][1].update(rows=2, global_start=1)
        builder.atomic_json(audit_path, audit)
        with self.assertRaisesRegex(ValueError, "metadata rows differ from approved cache.audit"):
            builder.derive_source_identities(folder, "crop", self.output, expected_rows=3, layout=self.layout)


def selection_fixture():
    certificates, checkpoints, cells = {}, {}, []
    for domain in builder.DOMAINS:
        protocol_hash = digest(domain + "protocol")
        records = {}
        for model, size in sorted(builder.strict.EXPECTED_PAIRS):
            records[f"{model}_{size}"] = {"model": model, "training_images": size,
                "checkpoint_sha256": digest(f"{domain}{model}{size}"), "protocol_sha256": protocol_hash, "selected_epoch": 1}
        certificates[domain] = {"passed": True, "complete": True, "completed_runs_verified": 8,
                                "protocol_sha256": protocol_hash, "runs": records}
        for model in builder.strict.MODELS:
            checkpoint_hash = records[f"{model}_1000000"]["checkpoint_sha256"]
            checkpoints[f"{model}:{domain}"] = {"checkpoint": {"path": f"{domain}-{model}.pt", "sha256": checkpoint_hash},
                                               "protocol": {"path": f"{domain}.json", "sha256": protocol_hash}}
            for tested in builder.DOMAINS:
                cells.append({"model": model, "trained_on": domain, "tested_on": tested,
                              "checkpoint_sha256": checkpoint_hash, "protocol_sha256": protocol_hash})
    return {"schema_version": "paired_preprocessing_matrix_v1", "checkpoints": checkpoints, "cells": cells}, certificates


class CheckpointAndPublicationTests(unittest.TestCase):
    def test_common_checkpoint_must_match_exact_selected_sha_from_each_certificate(self):
        manifest, certificates = selection_fixture()
        self.assertEqual(len(builder.selected_checkpoint_join(manifest, certificates)), 4)
        manifest["checkpoints"]["cnn:full_frame"]["checkpoint"]["sha256"] = digest("substituted checkpoint")
        with self.assertRaisesRegex(ValueError, "strict selected million-image checkpoint"):
            builder.selected_checkpoint_join(manifest, certificates)

    def test_either_tested_input_must_reuse_its_common_selected_checkpoint(self):
        manifest, certificates = selection_fixture()
        manifest["cells"][1]["checkpoint_sha256"] = digest("another checkpoint")
        with self.assertRaisesRegex(ValueError, "common selected checkpoint"):
            builder.selected_checkpoint_join(manifest, certificates)

    def test_partial_eight_run_selection_certificate_cannot_join(self):
        manifest, certificates = selection_fixture()
        certificates["full_frame"]["complete"] = False
        with self.assertRaisesRegex(ValueError, "must be final"):
            builder.selected_checkpoint_join(manifest, certificates)

    def test_postflight_failure_after_all_eight_cells_publishes_no_final_schema(self):
        manifest, certificates = selection_fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            builder.atomic_json(output / "progress.json", {"schema_version": "paired_preprocessing_matrix_progress_v1",
                                "passed": False, "complete": False, "cells": manifest["cells"]})
            with patch.object(builder, "verify_matrix") as verifier:
                with self.assertRaisesRegex(ValueError, "postflight changed"):
                    builder.final_publication(output, manifest, certificates, lambda: (_ for _ in ()).throw(ValueError("postflight changed")))
            verifier.assert_not_called()
            self.assertFalse((output / "matrix.json").exists())
            self.assertFalse((output / "ready-for-review.json").exists())
            self.assertEqual(builder.strict.read_json(output / "progress.json")["schema_version"], "paired_preprocessing_matrix_progress_v1")
            self.assertFalse((output / ".matrix-postflight-candidate.json").exists())

    def test_failed_second_postflight_quarantines_candidate_as_progress_only(self):
        manifest, certificates = selection_fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(builder, "verify_matrix", return_value={"passed": True, "complete": True}), \
                 patch.object(builder, "verify_manifest_references"):
                calls = []

                def postflight():
                    calls.append(True)
                    if len(calls) == 2:
                        raise ValueError("late postflight changed")

                with self.assertRaisesRegex(ValueError, "late postflight"):
                    builder.final_publication(output, manifest, certificates, postflight)
            candidate = builder.strict.read_json(output / ".matrix-postflight-candidate.json")
            self.assertEqual(candidate["schema_version"], "paired_preprocessing_matrix_progress_v1")
            self.assertFalse(candidate["passed"])
            self.assertFalse((output / "matrix.json").exists())

    def test_seven_cells_cannot_reach_final_matrix_verifier(self):
        manifest, certificates = selection_fixture()
        manifest["cells"].pop()
        with tempfile.TemporaryDirectory() as directory, patch.object(builder, "verify_matrix") as verifier:
            with self.assertRaisesRegex(ValueError, "all eight distinct cells"):
                builder.final_publication(Path(directory), manifest, certificates, lambda: None)
            verifier.assert_not_called()

    def test_successful_publication_links_both_certificates_and_identical_checkpoints(self):
        manifest, certificates = selection_fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for domain, certificate in certificates.items():
                builder.atomic_json(output / f"{domain}-selection-certificate.json", certificate)
            calls = []

            def postflight():
                calls.append(True)
                self.assertFalse((output / "matrix.json").exists())
                self.assertFalse((output / "ready-for-review.json").exists())

            with patch.object(builder, "verify_matrix", return_value={"passed": True, "complete": True}), \
                 patch.object(builder, "verify_manifest_references"):
                ready = builder.final_publication(output, manifest, certificates, postflight)
            self.assertEqual(len(calls), 2)
            self.assertEqual(builder.strict.read_json(output / "matrix.json")["schema_version"], "paired_preprocessing_matrix_v1")
            self.assertTrue(ready["ready_for_review"])
            self.assertEqual(ready["final_quality_and_slide_review"], "pending_external_review")
            self.assertEqual(len(ready["identical_selected_checkpoint_join"]), 4)
            self.assertEqual(set(ready["selection_certificates"]), set(builder.DOMAINS))
            self.assertFalse((output / ".matrix-postflight-candidate.json").exists())

    def test_snapshot_covers_all_six_artifacts_for_all_sixteen_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folders = {}
            for domain in builder.DOMAINS:
                inventory = {}
                for model, size in builder.strict.EXPECTED_PAIRS:
                    path = root / domain / f"{model}_{size}"
                    path.mkdir(parents=True)
                    inventory[model, size] = path
                    for name in builder.RUN_ARTIFACTS:
                        (path / name).write_bytes(b"tiny immutable artifact")
                folders[domain] = inventory
            snapshot = builder.run_artifact_snapshot(folders)
            self.assertEqual(len(snapshot), 96)
            (folders["crop"]["cnn", 1000] / "history.jsonl").write_bytes(b"changed")
            self.assertNotEqual(builder.run_artifact_snapshot(folders), snapshot)

    def test_strict_json_never_serializes_nonfinite_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            builder.atomic_json(path, {"unchanged": True})
            with self.assertRaises(ValueError):
                builder.atomic_json(path, {"score": float("nan")})
            self.assertEqual(builder.strict.read_json(path), {"unchanged": True})

    def test_every_actual_pass_uses_raw_logit_guard_before_scoring(self):
        class Fixed(torch.nn.Module):
            def forward(self, images):
                return torch.tensor([[0., 1.], [1., 0.]])

        model = Fixed()

        def evaluation(current, _loader, _device, **_kwargs):
            logits = current(torch.zeros(2, 3))
            return {"loss": 0.}, {"cat_score": logits.softmax(1)[:, 1].numpy()}

        with patch.object(builder, "evaluate", side_effect=evaluation):
            for _ in range(2):
                _, _, guard, policy = builder.actual_pass(model, {}, None, "cnn")
                self.assertEqual(guard, {"batches_checked": 1, "all_finite": True, "dtype": "float32",
                                       "shape": "[batch,2]", "validation_point": "before loss, softmax and argmax"})
                self.assertEqual(policy["precision"], "float32")
                # Synthetic receipt exercises the shared consumer contract; no
                # production receipt is emitted by this CPU fixture.
                builder.strict.verify_replay_receipt(
                    {"rows": 2, "batch_size": 256, "passed": True, "device": "cuda", "decision_rule": "raw_logit_argmax",
                     "all_rows_in_order": True, "prediction_disagreements": 0, "max_score_abs_error": 0.,
                     "execution_semantics": None, "raw_logit_validation": guard},
                    {"rows": 2, "batch_size": 256}, execution_semantics=None)
        self.assertFalse(model._forward_hooks)

    def test_historical_fastpath_default_and_scoped_canonical_override_are_recorded(self):
        from models.execution import EXACT_GELU

        class Fixed(torch.nn.Module):
            def forward(self, images):
                return torch.zeros(2, 2)

        def evaluation(model, _loader, _device, **_kwargs):
            model(torch.zeros(2, 3))
            return {"loss": 0.}, {}

        previous = torch.backends.mha.get_fastpath_enabled()
        with patch.object(builder, "evaluate", side_effect=evaluation), builder.fixed_evaluation_policy():
            _, _, _, legacy = builder.actual_pass(Fixed(), {}, None, "vit")
            _, _, _, canonical = builder.actual_pass(Fixed(), {"execution_semantics": EXACT_GELU}, None, "vit")
            self.assertTrue(legacy["mha_fastpath_enabled"])
            self.assertFalse(canonical["mha_fastpath_enabled"])
            self.assertTrue(torch.backends.mha.get_fastpath_enabled())
            for policy in (legacy, canonical):
                self.assertEqual(policy["cuda_matmul_fp32_precision"], "ieee")
                self.assertEqual(policy["cudnn_conv_fp32_precision"], "ieee")
        self.assertEqual(torch.backends.mha.get_fastpath_enabled(), previous)


if __name__ == "__main__":
    unittest.main()
