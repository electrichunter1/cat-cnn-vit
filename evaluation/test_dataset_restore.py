"""Small serialized-archive fixtures for cross-computer dataset restoration."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts import restore_dataset as restore
from scripts.audit_dataset_archive import audit_archive


class DatasetRestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.checkout = self.base / "checkout"
        self.checkout.mkdir()
        self.parts = self.base / "parts"
        self.parts.mkdir()
        self.photo = "data/assets/downloaded_images/train/cat/0123456789abcdef.jpg"
        self.payload = bytes(range(256)) * 8

    def archive(self, entries=None, *, jpg_count=1):
        entries = entries or [(self.photo, self.payload)]
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w:gz") as archive:
            for name, data in entries:
                info = tarfile.TarInfo(name)
                if isinstance(data, tarfile.TarInfo):
                    archive.addfile(data)
                else:
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
        blob = output.getvalue()
        chunks = [blob[:7], blob[7:37], blob[37:]]
        records = []
        for suffix, chunk in zip(("aa", "ab", "ac"), chunks):
            name = "dataset.tar.gz.part-" + suffix
            (self.parts / name).write_bytes(chunk)
            records.append({"name": name, "bytes": len(chunk),
                            "sha256": hashlib.sha256(chunk).hexdigest()})
        manifest = {"repository": restore.REPO, "release": restore.TAG,
                    "jpg_count": jpg_count, "parts": records,
                    "total_archive_bytes": len(blob)}
        self.manifest = self.parts / "dataset-archive.json"
        self.manifest.write_text(json.dumps(manifest))
        return blob

    def run_restore(self, *arguments):
        with patch.object(restore, "ROOT", self.checkout), patch.object(
                sys, "argv", ["restore_dataset", "--archive-dir", str(self.parts), *arguments]), redirect_stdout(io.StringIO()):
            restore.main()

    def target(self):
        return self.checkout / self.photo

    def test_stream_crosses_part_boundaries_and_closes_handles(self):
        blob = self.archive()
        joined = restore.JoinedParts(sorted(self.parts.glob("*.part-*")))
        with joined, io.BufferedReader(joined, buffer_size=11) as reader:
            self.assertEqual(reader.read(), blob)
        self.assertTrue(joined.closed)
        with self.assertRaises(ValueError):
            joined.readinto(bytearray(1))

    def test_restores_and_preserves_archive_and_identical_existing_file(self):
        self.archive()
        before = {p.name: p.read_bytes() for p in self.parts.iterdir()}
        self.run_restore()
        self.assertEqual(self.target().read_bytes(), self.payload)
        self.run_restore()
        self.assertEqual({p.name: p.read_bytes() for p in self.parts.iterdir()}, before)
        self.assertFalse(list(self.parts.glob("dataset-restore-*")))

    def test_differing_existing_file_aborts_before_installing_any_file(self):
        self.archive([(self.photo, self.payload), ("data/assets/new.txt", b"new")])
        self.target().parent.mkdir(parents=True)
        self.target().write_bytes(b"existing edit")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            self.run_restore()
        self.assertEqual(self.target().read_bytes(), b"existing edit")
        self.assertFalse((self.checkout / "data/assets/new.txt").exists())

    def test_count_mismatch_and_extra_local_images_abort_before_writes(self):
        self.archive(jpg_count=2)
        with self.assertRaisesRegex(ValueError, "Archive JPG count"):
            self.run_restore()
        self.assertFalse(self.target().exists())
        self.archive()
        extra = self.checkout / "data/assets/downloaded_images/test/cat/extra.jpg"
        extra.parent.mkdir(parents=True)
        extra.write_bytes(b"preserve")
        with self.assertRaisesRegex(ValueError, "outside the frozen archive"):
            self.run_restore()
        self.assertEqual(extra.read_bytes(), b"preserve")
        self.assertFalse(self.target().exists())

    def test_corrupt_part_and_duplicate_part_names_are_rejected(self):
        self.archive()
        (self.parts / "dataset.tar.gz.part-ab").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "failed verification"):
            self.run_restore()
        self.assertFalse(self.target().exists())
        self.archive()
        manifest = json.loads(self.manifest.read_text())
        manifest["parts"].append(manifest["parts"][0])
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Repeated archive part"):
            self.run_restore()

    def test_forbidden_paths_and_windows_aliases_are_rejected(self):
        for name in ("../outside", "/data/assets/absolute", "data/assets/../outside",
                     "data/assets/..\\outside", "data/assets/C:/outside",
                     "data/assets/NUL.jpg", "data/assets/file.txt ", "data/assets/file.txt:stream"):
            with self.subTest(name=name):
                self.archive([(name, b"bad"), (self.photo, self.payload)])
                with self.assertRaisesRegex(ValueError, "Unsafe member"):
                    self.run_restore()
                self.assertFalse(self.target().exists())

    def test_links_and_duplicate_file_members_are_rejected(self):
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            member = tarfile.TarInfo("data/assets/link")
            member.type, member.linkname = kind, "../outside"
            self.archive([("unused", member), (self.photo, self.payload)])
            with self.assertRaisesRegex(ValueError, "Unexpected member type"):
                self.run_restore()
        self.archive([(self.photo, self.payload), (self.photo, b"duplicate")])
        with self.assertRaisesRegex(ValueError, "Repeated or case-aliased"):
            self.run_restore()

    def test_existing_destination_symlink_is_preserved(self):
        self.archive()
        outside = self.base / "outside.jpg"
        outside.write_bytes(self.payload)
        self.target().parent.mkdir(parents=True)
        try:
            self.target().symlink_to(outside)
        except OSError:
            self.skipTest("This Windows account cannot create symlinks")
        with self.assertRaisesRegex(ValueError, "escapes|symbolic link"):
            self.run_restore()
        self.assertTrue(self.target().is_symlink())
        self.assertEqual(outside.read_bytes(), self.payload)

    def historical(self):
        path = self.base / "historical.json"
        path.write_text(json.dumps({"files": [{"path": "/old/downloaded_images/train/cat/0123456789abcdef.jpg",
                                             "sha256": hashlib.sha256(self.payload).hexdigest()}]}))
        return path

    def test_audit_matches_historical_bytes_without_extraction(self):
        self.archive()
        result = audit_archive(self.parts, self.historical())
        self.assertEqual(result["photographs_verified"], 1)
        self.assertEqual(result["split_counts"]["train"], 1)
        self.assertFalse(self.target().exists())

    def test_audit_integrity_checks_survive_python_optimization(self):
        self.archive()
        historical = self.historical()
        data = json.loads(historical.read_text())
        data["files"][0]["sha256"] = "0" * 64
        historical.write_text(json.dumps(data))
        root = Path(__file__).resolve().parents[1]
        output = self.base / "result.json"
        completed = subprocess.run([sys.executable, "-O", "scripts/audit_dataset_archive.py",
                                    str(self.parts), "--historical-audit", str(historical),
                                    "--output", str(output)], cwd=root, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("SHA-256 differs", completed.stderr)
        self.assertFalse(output.exists())

    def test_verify_only_checks_parts_without_restoration(self):
        self.archive()
        self.run_restore("--verify-only")
        self.assertFalse(self.target().exists())


if __name__ == "__main__":
    unittest.main()
