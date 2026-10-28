"""Prevent frozen training lists from changing labels or leaking test images.

Run with: .venv/bin/python -m unittest evaluation.test_manifest_selection
These tiny generated images test data boundaries; they are never training data.
"""

import csv
from pathlib import Path
import tempfile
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


if __name__ == "__main__":
    unittest.main()
