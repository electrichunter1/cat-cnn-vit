"""Tiny CPU fixtures for download overlap, receipt gates and cache restarts."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from data import imagenet_fullframe as fullframe
from data.imagenet_fullframe_source import DATASET, REVISION
from data.imagenet128_source import sha256
from scripts.prepare_fullframe_imagenet import verified_legacy_indices


class FullFrameStreamingTests(unittest.TestCase):
    def setUp(self):
        self.resources = contextlib.ExitStack()
        self.addCleanup(self.resources.close)
        self.folder = Path(self.resources.enter_context(tempfile.TemporaryDirectory()))
        self.resources.enter_context(patch.dict(fullframe.SPLIT_ROWS, {"train": 3, "validation": 2}, clear=True))
        self.resources.enter_context(patch.dict(fullframe.SPLIT_SHARDS, {"train": 2, "validation": 1}, clear=True))
        self.resources.enter_context(patch.object(fullframe.time, "sleep", side_effect=AssertionError("Unexpected source wait")))
        self.entries = []
        self.train = ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"]
        self.validation = "data/validation-00000-of-00001.parquet"
        (self.folder / "data").mkdir()
        for name, content in (("README.md", b"tiny fixture"), ("LICENSE", b"")):
            (self.folder / name).write_bytes(content)
            oid = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            self.entries.append({"type": "file", "path": name, "size": len(content), "oid": oid})
        names = [f"class {i}" for i in range(1000)]
        for number, name in zip((281, 282, 283, 284, 285), ("tabby", "tiger cat", "Persian cat", "Siamese", "Egyptian cat")):
            names[number] = name
        metadata = {b"huggingface": json.dumps({"info": {"features": {"label": {"names": names}}}}).encode()}
        counter = 0
        for path, labels in ((self.train[0], [281, 0]), (self.train[1], [282]), (self.validation, [283, 1])):
            rows = []
            for label in labels:
                buffer = io.BytesIO()
                Image.new("RGB", (8 + counter, 4), (counter * 20, 5, 10)).save(buffer, format="PNG")
                rows.append({"image": {"bytes": buffer.getvalue(), "path": f"photo-{counter}.PNG"}, "label": label})
                counter += 1
            table = pa.Table.from_pylist(rows).replace_schema_metadata(metadata)
            source = self.folder / path
            pq.write_table(table, source, row_group_size=1)
            size = source.stat().st_size
            self.entries.append({"type": "file", "path": path, "size": size, "oid": "a" * 40,
                                 "lfs": {"oid": sha256(source), "size": size}})
        self.write_json("source-tree.json", self.entries)
        self.publish(complete=True)

    def write_json(self, name, value):
        (self.folder / name).write_text(json.dumps(value), encoding="utf-8")

    def publish(self, paths=None, complete=False):
        paths = set(paths if paths is not None else (entry["path"] for entry in self.entries))
        files = []
        for entry in self.entries:
            if entry["path"] in paths:
                files.append({"path": entry["path"], "bytes": entry["size"], "sha256": sha256(self.folder / entry["path"]),
                              "source_lfs_sha256": entry.get("lfs", {}).get("oid"),
                              "source_git_blob": entry["oid"], "verified": True})
        value = {"dataset": DATASET, "revision": REVISION, "files": files}
        if complete:
            value["completed_at_utc"] = "fixture-complete"
        self.write_json("download-provenance.json", value)
        return value

    def prepare(self, overlap=False):
        with contextlib.redirect_stdout(io.StringIO()):
            return fullframe.prepare_cache(self.folder, workers=1, wait_for_verified_source=overlap)

    def stop_after_journal(self, shard_count):
        original = fullframe.atomic_json

        def interrupt(path, value):
            original(path, value)
            if Path(path).name == "train-progress.json" and len(value["shards"]) == shard_count:
                raise RuntimeError("fixture interruption after committed journal")

        with patch.object(fullframe, "atomic_json", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
                self.prepare()

    def test_future_shard_is_not_opened_until_receipt_and_source_arrive(self):
        future = self.folder / self.train[1]
        staged = self.folder / "future.staged"
        future.replace(staged)
        self.publish({"README.md", "LICENSE", self.train[0]})
        opened = []
        parquet_file = pq.ParquetFile
        waits = []

        def open_record(path, *args, **kwargs):
            opened.append(Path(path).relative_to(self.folder).as_posix())
            return parquet_file(path, *args, **kwargs)

        def advance(_seconds):
            waits.append(True)
            if len(waits) == 1:
                self.assertFalse(future.exists())
                self.assertEqual(opened, [self.train[0]])
                journal = json.loads((self.folder / "cache/train-progress.json").read_text())
                self.assertEqual(len(journal["shards"]), 1)
                staged.replace(future)
                self.publish({"README.md", "LICENSE", *self.train})
            elif len(waits) == 2:
                self.assertNotIn(self.validation, opened)
                self.publish(complete=True)
            else:
                self.fail("Unexpected extra source wait")

        with patch.object(pq, "ParquetFile", side_effect=open_record), patch.object(fullframe.time, "sleep", side_effect=advance):
            audit = self.prepare(overlap=True)
        self.assertEqual(len(waits), 2)
        self.assertEqual(audit["splits"]["train"]["rows"], 3)
        self.assertEqual(audit["splits"]["validation"]["metadata_rows"], 2)

    def test_torn_or_missing_provenance_is_pending_in_overlap_mode(self):
        for missing in (False, True):
            with self.subTest(missing=missing):
                path = self.folder / "download-provenance.json"
                if missing:
                    path.unlink()
                else:
                    path.write_text('{"dataset":', encoding="utf-8")
                with patch.object(fullframe.time, "sleep", side_effect=lambda _seconds: self.publish(complete=True)):
                    fullframe._verified_source(self.folder, self.entries[2], self.entries, True)

    def test_corrupt_receipts_fail_before_any_parquet_open(self):
        changes = ({"verified": False}, {"bytes": 1}, {"sha256": "0" * 64}, {"source_lfs_sha256": "0" * 64})
        for change in changes:
            with self.subTest(change=change):
                provenance = self.publish(complete=True)
                provenance["files"][2].update(change)
                self.write_json("download-provenance.json", provenance)
                with patch.object(pq, "ParquetFile", side_effect=AssertionError("Unverified metadata open")):
                    with self.assertRaisesRegex(ValueError, "receipt differs"):
                        self.prepare(overlap=True)

    def test_receipt_dataset_and_revision_must_match(self):
        for field, value in (("dataset", "another/dataset"), ("revision", "0" * 40)):
            with self.subTest(field=field):
                provenance = self.publish(complete=True)
                provenance[field] = value
                self.write_json("download-provenance.json", provenance)
                with self.assertRaisesRegex(ValueError, "dataset or revision differs"):
                    self.prepare(overlap=True)

    def test_receipt_does_not_replace_independent_source_rehash(self):
        source = self.folder / self.train[0]
        content = bytearray(source.read_bytes())
        content[10] ^= 1
        source.write_bytes(content)
        with patch.object(pq, "ParquetFile", side_effect=AssertionError("Corrupt source metadata open")):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                self.prepare(overlap=True)

    def test_completed_prefix_restart_skips_decode_and_validates_segments(self):
        self.stop_after_journal(1)
        original = fullframe.decode_original
        decoded = []

        def decode(record):
            decoded.append(record["path"])
            return original(record)

        with patch.object(fullframe, "decode_original", side_effect=decode):
            audit = self.prepare()
        self.assertNotIn("photo-0.PNG", decoded)
        self.assertNotIn("photo-1.PNG", decoded)
        self.assertEqual(len(audit["splits"]["train"]["shards"]), 2)

    def test_restart_after_final_shard_before_receipt_has_no_unbound_variable(self):
        self.stop_after_journal(2)
        self.assertFalse((self.folder / "cache/train-audit.json").exists())
        audit = self.prepare()
        self.assertEqual(audit["splits"]["train"]["metadata_rows"], 3)

    def test_restart_during_partial_to_final_array_renames(self):
        self.stop_after_journal(2)
        partial = self.folder / "cache/train-images.partial.npy"
        partial.replace(self.folder / "cache/train-images.npy")
        audit = self.prepare()
        self.assertEqual(audit["splits"]["train"]["rows"], 3)
        self.assertFalse(any((self.folder / "cache").glob("train-*.partial.npy")))

    def test_complete_cache_reuse_rechecks_source_and_cache_bytes(self):
        first = self.prepare()
        with patch.object(fullframe, "decode_original", side_effect=AssertionError("Unexpected repeated decode")):
            second = self.prepare()
        self.assertEqual(first, second)
        mapping = np.load(self.folder / "cache/train-images.npy", mmap_mode="r+", allow_pickle=False)
        mapping[0, 0, 0, 0] ^= 1
        mapping.flush()
        mapping._mmap.close()
        with self.assertRaisesRegex(ValueError, "cache changed"):
            self.prepare()

    def test_each_of_six_completed_cache_segments_is_checked_on_resume(self):
        self.stop_after_journal(1)
        for kind in fullframe._schemas(3):
            with self.subTest(kind=kind):
                mapping = np.load(self.folder / f"cache/train-{kind}.partial.npy", mmap_mode="r+", allow_pickle=False)
                original = mapping[0].copy()
                if kind == "source-identities":
                    mapping[0] = b"modified"
                else:
                    mapping[0] = np.zeros_like(mapping[0])
                    if np.array_equal(mapping[0], original):
                        mapping[0] = np.ones_like(mapping[0])
                mapping.flush()
                mapping._mmap.close()
                with self.assertRaisesRegex(ValueError, "segment changed"):
                    self.prepare()
                mapping = np.load(self.folder / f"cache/train-{kind}.partial.npy", mmap_mode="r+", allow_pickle=False)
                mapping[0] = original
                mapping.flush()
                mapping._mmap.close()

    def test_partial_array_schema_is_validated(self):
        self.stop_after_journal(1)
        path = self.folder / "cache/train-labels.partial.npy"
        np.save(path, np.zeros(3, dtype=np.int32), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "schema differs"):
            self.prepare()

    def test_journal_prefix_offset_digest_and_count_are_validated(self):
        self.stop_after_journal(1)
        path = self.folder / "cache/train-progress.json"
        original = json.loads(path.read_text())
        for field, value in (("path", self.train[1]), ("sha256", "0" * 64), ("global_start", 1), ("rows", 4)):
            with self.subTest(field=field):
                modified = json.loads(json.dumps(original))
                modified["shards"][0][field] = value
                path.write_text(json.dumps(modified), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.prepare()
        path.write_text(json.dumps(original), encoding="utf-8")

    def test_actual_total_must_equal_expected_and_never_exceed_allocation(self):
        for expected in (2, 4):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                # Reuse tiny source files without a previous case's cache/journal.
                import shutil
                folder = Path(directory)
                for name in ("source-tree.json", "download-provenance.json", "README.md", "LICENSE"):
                    shutil.copyfile(self.folder / name, folder / name)
                shutil.copytree(self.folder / "data", folder / "data")
                with patch.dict(fullframe.SPLIT_ROWS, {"train": expected, "validation": 2}, clear=True):
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "total|allocated"):
                        fullframe.prepare_cache(folder, workers=1)
                self.assertFalse((folder / "cache/cache-audit.json").exists())

    def test_final_gate_waits_for_complete_marker(self):
        self.publish(complete=False)

        def finish(_seconds):
            self.assertFalse((self.folder / "cache/cache-audit.json").exists())
            self.assertTrue((self.folder / "cache/validation-audit.json").exists())
            self.publish(complete=True)

        with patch.object(fullframe.time, "sleep", side_effect=finish):
            self.prepare(overlap=True)
        self.assertTrue((self.folder / "cache/cache-audit.json").exists())

    def test_final_gate_rejects_incomplete_or_duplicate_manifest_coverage(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                provenance = self.publish(complete=True)
                if duplicate:
                    provenance["files"].append(provenance["files"][0])
                else:
                    provenance["files"].pop(0)
                self.write_json("download-provenance.json", provenance)
                with self.assertRaisesRegex(ValueError, "coverage|cover|duplicate"):
                    self.prepare(overlap=True)
                self.assertFalse((self.folder / "cache/cache-audit.json").exists())

    def test_source_code_drift_blocks_final_audit_publication(self):
        hashes = fullframe._code_hashes()
        checks = 0

        def current():
            nonlocal checks
            checks += 1
            return hashes if checks < 6 else {**hashes, "data/full_frame.py": "0" * 64}

        with patch.object(fullframe, "_code_hashes", side_effect=current):
            with self.assertRaisesRegex(ValueError, "code.*changed"):
                self.prepare()
        self.assertFalse((self.folder / "cache/cache-audit.json").exists())

    def test_legacy_membership_requires_approved_fingerprint(self):
        path = self.folder / "old-indices.npz"
        np.savez_compressed(path, validation=np.array([1, 2]))
        with self.assertRaisesRegex(ValueError, "Historical frozen indices differ"):
            verified_legacy_indices(path, {"indices_sha256": "0" * 64})
        result = verified_legacy_indices(path, {"indices_sha256": sha256(path)})
        np.testing.assert_array_equal(result["validation"], [1, 2])


if __name__ == "__main__":
    unittest.main()
