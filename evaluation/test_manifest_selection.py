"""Prevent frozen training lists from changing labels or leaking test images.

Run with: .venv/bin/python -m unittest evaluation.test_manifest_selection
These tiny generated images test data boundaries; they are never training data.
"""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

from PIL import Image
from data.cat_data import build_dataset, select_manifest


class FrozenManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.assets = Path(self.temp.name) / "assets"
        image_root = self.assets / "downloaded_images"
        number = 0
        for split in ("train", "validation", "test"):
            for label in ("not_cat", "cat"):
                number += 1
                image_id = f"{number:016x}"
                folder = image_root / split / label
                folder.mkdir(parents=True)
                Image.new("RGB", (16, 16), (number, 0, 0)).save(folder / f"{image_id}.jpg")
                (self.assets / f"{split}_{label}.txt").write_text(f"{split}/{image_id}\n")
        self.dataset = build_dataset(image_root, "train")
        self.image_root = image_root.resolve()
        self.csv = self.assets / "selection.csv"

    def write(self, rows):
        with self.csv.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "target"])
            writer.writerows(rows)

    def test_preserves_exact_order_and_counts(self):
        rows = self.dataset.samples[::-1]
        self.write(rows)
        chosen = select_manifest(self.dataset, self.csv)
        self.assertEqual(chosen.samples, rows)
        self.assertEqual(chosen.targets, [1, 0])
        self.assertIs(chosen.transform, self.dataset.transform)

    def test_rejects_test_image(self):
        test = build_dataset(self.assets, "test")
        self.write([self.dataset.samples[0], test.samples[1]])
        with self.assertRaisesRegex(ValueError, "not in the checked train split"):
            select_manifest(self.dataset, self.csv)

    def test_rejects_changed_label(self):
        self.write([(self.dataset.samples[0][0], 1), self.dataset.samples[1]])
        with self.assertRaisesRegex(ValueError, "conflicts with the official label"):
            select_manifest(self.dataset, self.csv)

    def test_rejects_repeated_photo(self):
        self.write(self.dataset.samples + [self.dataset.samples[0]])
        with self.assertRaisesRegex(ValueError, "Repeated image"):
            select_manifest(self.dataset, self.csv)

    def test_rejects_empty_or_single_class(self):
        for rows in ([], self.dataset.samples[:1]):
            with self.subTest(rows=rows):
                self.write(rows)
                with self.assertRaisesRegex(ValueError, "both classes"):
                    select_manifest(self.dataset, self.csv)

    def historical_rows(self, dataset=None, prefix="C:\\Users\\student\\Documents\\GitHub\\cat-cnn-vit\\data\\assets\\downloaded_images"):
        dataset = dataset or self.dataset
        rows = []
        for path, target in dataset.samples:
            suffix = Path(path).relative_to(self.image_root).as_posix()
            separator = "\\" if "\\" in prefix else "/"
            rows.append((prefix + separator + suffix.replace("/", separator), target))
        return rows

    def test_replays_windows_absolute_paths_and_preserves_source_bytes(self):
        self.write(self.historical_rows())
        before = self.csv.read_bytes()
        selected = select_manifest(self.dataset, self.csv)
        self.assertEqual(selected.samples, self.dataset.samples)
        self.assertEqual(self.csv.read_bytes(), before)

    def test_replays_mac_absolute_paths_on_another_checkout(self):
        self.write(self.historical_rows(prefix="/Users/another/Desktop/old-project/data/assets/downloaded_images"))
        self.assertEqual(select_manifest(self.dataset, self.csv).samples, self.dataset.samples)

    def test_replays_relative_split_class_paths(self):
        rows = [(Path(path).relative_to(self.image_root).as_posix(), target)
                for path, target in self.dataset.samples]
        self.write(rows)
        self.assertEqual(select_manifest(self.dataset, self.csv).samples, self.dataset.samples)

    def test_rejects_traversal_even_when_it_would_resolve_to_a_known_file(self):
        first, target = self.dataset.samples[0]
        cases = [str(Path(first).parent / ".." / "not_cat" / Path(first).name),
                 "C:\\old\\..\\downloaded_images\\train\\not_cat\\" + Path(first).name,
                 "downloaded_images/train/cat/../not_cat/" + Path(first).name]
        for path in cases:
            with self.subTest(path=path):
                self.write([(path, target), self.dataset.samples[1]])
                with self.assertRaisesRegex(ValueError, "traversal"):
                    select_manifest(self.dataset, self.csv)

    def test_rejects_duplicate_aliases_for_the_same_photo(self):
        self.write(self.dataset.samples + self.historical_rows()[:1])
        with self.assertRaisesRegex(ValueError, "Repeated image"):
            select_manifest(self.dataset, self.csv)

    def test_rejects_historical_other_split_and_wrong_label(self):
        test = build_dataset(self.assets, "test")
        self.write([self.dataset.samples[0], self.historical_rows(test)[1]])
        with self.assertRaisesRegex(ValueError, "not in the checked train split"):
            select_manifest(self.dataset, self.csv)
        rows = self.historical_rows()
        self.write([(rows[0][0], 1), rows[1]])
        with self.assertRaisesRegex(ValueError, "conflicts with the official label"):
            select_manifest(self.dataset, self.csv)

    def test_does_not_resolve_an_arbitrary_outside_path_by_basename(self):
        first, target = self.dataset.samples[0]
        self.write([("/arbitrary/outside/" + Path(first).name, target), self.dataset.samples[1]])
        with self.assertRaisesRegex(ValueError, "not in the checked train split"):
            select_manifest(self.dataset, self.csv)

    def test_rejects_ambiguous_marker_and_symlink_escape(self):
        rows = self.historical_rows()
        ambiguous = rows[0][0].replace("data\\assets", "downloaded_images\\data\\assets")
        self.write([(ambiguous, rows[0][1]), rows[1]])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            select_manifest(self.dataset, self.csv)
        link_id = "1111111111111111"
        outside = self.assets / (link_id + ".jpg")
        Image.new("RGB", (16, 16)).save(outside)
        link = self.image_root / "train" / "not_cat" / outside.name
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            return  # Windows without symlink privileges still runs every other boundary check.
        self.write([("C:/old/downloaded_images/train/not_cat/" + outside.name, 0), rows[1]])
        with self.assertRaisesRegex(ValueError, "escapes the dataset root"):
            select_manifest(self.dataset, self.csv)

    def test_evaluation_cli_replays_frozen_subset_without_editing_it(self):
        # Add two more test files; the explicit CSV must still score only the
        # original pair. This catches silently rebuilding the whole current split.
        frozen = build_dataset(self.assets, "test")
        self.write(self.historical_rows(frozen))
        source_bytes = self.csv.read_bytes()
        for label, number in (("not_cat", 100), ("cat", 101)):
            image_id = f"{number:016x}"
            Image.new("RGB", (16, 16), (number, 3, 5)).save(
                self.image_root / "test" / label / (image_id + ".jpg"))
            with (self.assets / f"test_{label}.txt").open("a") as handle:
                handle.write(f"test/{image_id}\n")
        self.assertEqual(len(build_dataset(self.assets, "test")), 4)
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "runs/cnn_all_100808_images_seed42_20261014/best.pt"
        output = self.assets / "evaluation-result"
        completed = subprocess.run([
            sys.executable, "-m", "evaluation.evaluate", str(checkpoint),
            "--split", "test", "--data-root", str(self.assets),
            "--manifest", str(self.csv), "--device", "cpu", "--batch-size", "2",
            "--output", str(output),
        ], cwd=root, text=True, capture_output=True, timeout=90)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        metrics = json.loads((output / "metrics.json").read_text())
        self.assertEqual(metrics["images"], 2)
        self.assertEqual(metrics["source_manifest_sha256"], hashlib.sha256(source_bytes).hexdigest())
        self.assertEqual(self.csv.read_bytes(), source_bytes)
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), 2)

    def test_rejects_an_official_id_symlink_already_present_in_dataset(self):
        original = Path(self.dataset.samples[0][0])
        outside = self.assets / "outside.jpg"
        Image.new("RGB", (16, 16)).save(outside)
        original.unlink()
        try:
            original.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("This Windows account cannot create symlinks")
        rebuilt = build_dataset(self.assets, "train")
        for rows in (rebuilt.samples, self.historical_rows(rebuilt)):
            with self.subTest(rows=rows):
                self.write(rows)
                with self.assertRaisesRegex(ValueError, "escapes the dataset root"):
                    select_manifest(rebuilt, self.csv)


if __name__ == "__main__":
    unittest.main()
