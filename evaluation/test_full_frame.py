"""Preserve scene boundaries and replay saved preprocessing consistently."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch

from data.cat_data import build_transform, NORMALIZE_MEAN, NORMALIZE_STD
from data.full_frame import FILL_RGB, FullFrameResize, checkpoint_preprocessing, letterbox_geometry
from data.imagenet_fullframe import decode_original
from inference.predict import main as predict_main
from training.train import make_model
from training.imagenet_scale import checkpoint, load_protocol
from data.imagenet128_source import REVISION


class FullFrameTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_fit_geometry_covers_full_source_and_has_valid_padding(self):
        for width, height in ((400, 200), (200, 400), (127, 127), (1, 10000), (10000, 1)):
            with self.subTest(size=(width, height)):
                g = letterbox_geometry(width, height)
                self.assertEqual(g["source_box_xyxy"], [0, 0, width, height])
                self.assertEqual(g["left"] + g["resized_width"] + g["right"], 128)
                self.assertEqual(g["top"] + g["resized_height"] + g["bottom"], 128)
                self.assertGreaterEqual(min(g["resized_width"], g["resized_height"]), 1)
                self.assertEqual(max(g["resized_width"], g["resized_height"]), 128)
        for bad in (0, -1, True, 128.0):
            with self.assertRaises(ValueError):
                FullFrameResize(bad)

    def test_all_four_edge_landmarks_survive_landscape_and_portrait(self):
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        for width, height in ((400, 200), (200, 400)):
            image = Image.new("RGB", (width, height), (20, 20, 20))
            draw = ImageDraw.Draw(image)
            for box, color in zip(((0, 0, 40, 40), (width - 41, 0, width - 1, 40),
                                   (0, height - 41, 40, height - 1), (width - 41, height - 41, width - 1, height - 1)), colors):
                draw.rectangle(box, fill=color)
            result = np.array(FullFrameResize()(image))
            g = letterbox_geometry(width, height)
            for (x, y), color in zip(((g["left"] + 2, g["top"] + 2),
                                      (g["left"] + g["resized_width"] - 3, g["top"] + 2),
                                      (g["left"] + 2, g["top"] + g["resized_height"] - 3),
                                      (g["left"] + g["resized_width"] - 3, g["top"] + g["resized_height"] - 3)), colors):
                np.testing.assert_array_equal(result[y, x], color)
            np.testing.assert_array_equal(result[0, 0], FILL_RGB)
            self.assertEqual(result.shape, (128, 128, 3))

    def test_letterbox_normalization_and_square_input_are_deterministic(self):
        image = Image.new("RGB", (400, 200), (255, 0, 0))
        transform = build_transform(128, preprocessing="letterbox")
        x = transform(image)
        torch.testing.assert_close(x, transform(image), atol=0, rtol=0)
        expected_pad = (torch.tensor(FILL_RGB) / 255 - torch.tensor(NORMALIZE_MEAN)) / torch.tensor(NORMALIZE_STD)
        torch.testing.assert_close(x[:, 0, 0], expected_pad)
        self.assertLess(float(expected_pad.abs().max()), .01)
        square = Image.new("RGB", (128, 128), (10, 20, 30))
        np.testing.assert_array_equal(np.array(FullFrameResize()(square)), np.array(square))

    def test_original_decoder_retains_original_identity_dimensions_and_hash(self):
        image = Image.new("RGB", (400, 200), (7, 9, 11))
        buffer = io.BytesIO(); image.save(buffer, format="PNG")
        pixels, digest, original_digest, dimensions, identity = decode_original({"bytes": buffer.getvalue(), "path": "fixture.PNG"})
        np.testing.assert_array_equal(dimensions, [400, 200])
        self.assertEqual(identity, b"fixture.PNG")
        self.assertEqual(digest.tobytes(), hashlib.sha256(pixels.tobytes()).digest())
        original = np.ascontiguousarray(np.array(image).transpose(2, 0, 1))
        self.assertEqual(original_digest.tobytes(), hashlib.sha256(struct.pack("<II", 400, 200) + original.tobytes()).digest())
        with self.assertRaises(ValueError):
            decode_original({"bytes": buffer.getvalue()})

    def test_saved_preprocessing_is_used_at_prediction_and_old_defaults_remain(self):
        self.assertEqual(checkpoint_preprocessing({}), "stretch")
        with self.assertRaises(ValueError):
            checkpoint_preprocessing({"preprocessing": "center_crop"})
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            photo = folder / "wide.png"
            image = Image.new("RGB", (400, 200), (200, 40, 70)); image.save(photo)
            for name in ("cnn", "vit"):
                torch.manual_seed(491)
                model = make_model(name).eval()
                for mode in ("letterbox", "stretch"):
                    saved = {"model_config": {"name": name, "image_size": 128}, "model_state_dict": model.state_dict(),
                             "class_to_idx": {"not_cat": 0, "cat": 1}, "epoch": 0}
                    if mode == "letterbox": saved["preprocessing"] = mode
                    path = folder / f"{name}_{mode}.pt"; torch.save(saved, path)
                    with torch.inference_mode():
                        expected = model(build_transform(128, preprocessing=mode)(image)[None]).softmax(1)[0, 1].item()
                    output = io.StringIO()
                    with patch.object(sys, "argv", ["predict", str(path), str(photo), "--device", "cpu"]), contextlib.redirect_stdout(output):
                        predict_main()
                    actual = json.loads(output.getvalue())
                    self.assertEqual(actual["preprocessing"], mode)
                    self.assertAlmostEqual(actual["scores"]["cat"], expected, places=6)

    def test_cached_checkpoint_records_letterbox_and_rejects_cropped_source_relabel(self):
        saved = checkpoint(make_model("cnn"), "cnn", 1, {"protocol": {"input_preprocessing": "letterbox"}})
        self.assertEqual(saved["preprocessing"], "letterbox")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps({"revision": REVISION, "cat_classes": [281, 282, 283, 284, 285],
                                        "input_preprocessing": "letterbox"}))
            with self.assertRaisesRegex(ValueError, "cropped mirror"):
                load_protocol(path, Path(temporary), require_approval=False)


if __name__ == "__main__":
    unittest.main()
