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
from data.full_frame import FILL_RGB, FullFrameResize, checkpoint_preprocessing, letterbox_geometry, full_frame_spec
from data.imagenet_fullframe import decode_original
from inference.predict import main as predict_main
from training.train import make_model, load_checkpoint
from training.imagenet_scale import checkpoint, load_protocol, normalization_tensors, preprocess_batch, train_epoch, make_loader, make_optimizer, weighted_example_loss
from data.imagenet128_source import REVISION
from models.execution import EXACT_GELU, execution_policy, checkpoint_execution, validate_checkpoint_execution
from evaluation.interpret import vit_rollout
from evaluation.imagenet_explain import validate_cache_contract, verify_cache_file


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
                    if mode == "letterbox":
                        saved["preprocessing"] = mode
                        saved["preprocessing_spec"] = full_frame_spec()
                        saved["execution_semantics"] = EXACT_GELU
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
        saved = checkpoint(make_model("cnn"), "cnn", 1, {"protocol": {"input_preprocessing": "letterbox", "preprocessing_spec": full_frame_spec(), "execution_semantics": EXACT_GELU}})
        self.assertEqual(saved["preprocessing"], "letterbox")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps({"revision": REVISION, "cat_classes": [281, 282, 283, 284, 285],
                                        "input_preprocessing": "letterbox"}))
            with self.assertRaisesRegex(ValueError, "cropped mirror"):
                load_protocol(path, Path(temporary), require_approval=False)

    def test_exif_rotation_preserves_all_four_oriented_corners(self):
        image = Image.new("RGB", (400, 200), (20, 20, 20))
        draw = ImageDraw.Draw(image)
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        for box, color in zip(((0, 0, 40, 40), (359, 0, 399, 40), (0, 159, 40, 199), (359, 159, 399, 199)), colors):
            draw.rectangle(box, fill=color)
        exif = image.getexif(); exif[274] = 6
        buffer = io.BytesIO(); image.save(buffer, format="PNG", exif=exif)
        decoded, _, _, dims, _ = decode_original({"bytes": buffer.getvalue(), "path": "rotated.PNG"})
        np.testing.assert_array_equal(dims, [200, 400])
        for (x, y), color in zip(((34, 2), (93, 2), (34, 125), (93, 125)), (colors[2], colors[0], colors[3], colors[1])):
            np.testing.assert_array_equal(decoded[:, y, x], color)
        with Image.open(io.BytesIO(buffer.getvalue())) as loaded:
            actual = build_transform(128, preprocessing="letterbox")(loaded.convert("RGB"))
        expected = (torch.from_numpy(decoded.copy()).float() / 255 - torch.tensor(NORMALIZE_MEAN)[:, None, None]) / torch.tensor(NORMALIZE_STD)[:, None, None]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_versioned_spec_rejects_missing_or_changed_recipe(self):
        saved = {"preprocessing": "letterbox", "model_config": {"image_size": 128}}
        with self.assertRaises(ValueError): checkpoint_preprocessing(saved)
        saved["preprocessing_spec"] = full_frame_spec()
        self.assertEqual(checkpoint_preprocessing(saved), "letterbox")
        for key, changed in (("version", "future"), ("fill_rgb", [0, 0, 0]), ("canvas_size", 256), ("implementation_sha256", "wrong")):
            altered = {**saved, "preprocessing_spec": {**saved["preprocessing_spec"], key: changed}}
            with self.assertRaises(ValueError): checkpoint_preprocessing(altered)

    def test_exact_gelu_execution_is_scoped_and_matches_instrumented_forward(self):
        previous = torch.backends.mha.get_fastpath_enabled()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = make_model("vit").eval().to(device)
        x = torch.randn(1, 3, 128, 128, device=device)
        with execution_policy(EXACT_GELU):
            self.assertFalse(torch.backends.mha.get_fastpath_enabled())
            with torch.no_grad(): native = model(x)
            _, replay, _ = vit_rollout(model, x, "none")
            torch.testing.assert_close(replay, native, atol=2e-5, rtol=1e-5)
        self.assertEqual(torch.backends.mha.get_fastpath_enabled(), previous)

    def test_explanations_reject_mismatched_spec_and_audited_cache_bytes(self):
        saved = {"preprocessing": "letterbox", "preprocessing_spec": full_frame_spec(),
                 "model_config": {"image_size": 128}, "execution_semantics": EXACT_GELU}
        metadata = {"input_preprocessing": "letterbox", "preprocessing_spec": full_frame_spec()}
        self.assertFalse(validate_cache_contract(saved, metadata)["explicit_cross_preprocessing_override"])
        wrong = {**metadata, "preprocessing_spec": {**metadata["preprocessing_spec"], "fill_rgb": [0, 0, 0]}}
        with self.assertRaisesRegex(ValueError, "explicit"):
            validate_cache_contract(saved, wrong)
        self.assertTrue(validate_cache_contract(saved, wrong, True)["explicit_cross_preprocessing_override"])
        with self.assertRaisesRegex(ValueError, "actual cache audit"):
            validate_cache_contract(saved, None, True)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pixels.npy"
            np.save(path, np.zeros((1, 3, 128, 128), dtype=np.uint8))
            audit = {"splits": {"validation": {"cache_files": [{"path": "cache/pixels.npy", "bytes": path.stat().st_size,
                                                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]}}}
            verify_cache_file(path, audit)
            np.save(path, np.ones((1, 3, 128, 128), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "audited bytes"):
                verify_cache_file(path, audit)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA normalization and pre-step guard")
    def test_cached_normalization_matches_and_nonfinite_loss_blocks_update(self):
        device = torch.device("cuda")
        pixels = torch.randint(0, 256, (2, 3, 128, 128), dtype=torch.uint8)
        normal = normalization_tensors(device)
        for training in (False, True):
            a = preprocess_batch(pixels, device, training=training, generator=torch.Generator(device=device).manual_seed(114))
            b = preprocess_batch(pixels, device, training=training, generator=torch.Generator(device=device).manual_seed(114), normalization=normal)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        class Tiny(torch.utils.data.Dataset):
            indices = np.arange(2)
            targets = np.array([0, 1])
            def __len__(self): return 2
            def __getitem__(self, index): return pixels[index], int(self.targets[index]), index
        model = make_model("cnn").to(device)
        optimizer = make_optimizer(model, .0003, .0001)
        before = [p.detach().clone() for p in model.parameters()]
        def bad_loss(logits, target, weights):
            # Infinite loss with finite gradients catches guards that only test norm.
            return weighted_example_loss(logits, target, weights) + float("inf")
        with patch("training.imagenet_scale.weighted_example_loss", side_effect=bad_loss):
            with self.assertRaisesRegex(RuntimeError, "optimizer update blocked"):
                train_epoch(model, make_loader(Tiny(), 2, 0, training=True), device, optimizer,
                            torch.ones(2, device=device), precision="bf16", epoch=0, seed=42,
                            combine_finite_checks=True, cache_normalization=True)
        self.assertEqual(len(optimizer.state), 0)
        for old, parameter in zip(before, model.parameters()):
            torch.testing.assert_close(old, parameter, atol=0, rtol=0)

    def test_versioned_checkpoint_rejects_missing_wrong_execution_and_raw_crop_inference(self):
        from evaluation.evaluate import main as evaluate_main
        model = make_model("cnn")
        saved = {"model_config": {"name": "cnn", "image_size": 128}, "model_state_dict": model.state_dict(),
                 "class_to_idx": {"not_cat": 0, "cat": 1}, "epoch": 0,
                 "preprocessing": "letterbox", "preprocessing_spec": full_frame_spec()}
        metadata = {"input_preprocessing": "letterbox", "preprocessing_spec": full_frame_spec()}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.pt"
            for policy in (None, {"version": "wrong"}):
                if policy is None: saved.pop("execution_semantics", None)
                else: saved["execution_semantics"] = policy
                torch.save(saved, path)
                with self.assertRaisesRegex(ValueError, "execution"):
                    load_checkpoint(path, "cpu")
                with self.assertRaisesRegex(ValueError, "execution"):
                    validate_cache_contract(saved, metadata)
                for function, arguments in ((predict_main, ["predict", str(path), "unused.png", "--device", "cpu"]),
                                             (evaluate_main, ["evaluate", str(path), "--device", "cpu"])):
                    with patch.object(sys, "argv", arguments), self.assertRaisesRegex(ValueError, "execution"):
                        function()
            historical = {key: value for key, value in saved.items() if key not in ("preprocessing", "preprocessing_spec", "execution_semantics")}
            historical["training_config"] = {"protocol": {"dataset": "benjamin-paine/imagenet-1k-128x128"}}
            torch.save(historical, path)
            self.assertEqual(checkpoint_preprocessing(historical), "source_crop_128")
            with patch.object(sys, "argv", ["predict", str(path), "unused.png", "--device", "cpu"]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit): predict_main()

    @unittest.skipUnless(torch.backends.cuda.is_built(), "CUDA precision policy")
    def test_execution_policy_sets_ieee_and_restores_tf32_even_on_error(self):
        previous = (torch.backends.mha.get_fastpath_enabled(), torch.backends.cuda.matmul.fp32_precision,
                    torch.backends.cudnn.conv.fp32_precision, torch.backends.cudnn.benchmark)
        try:
            torch.backends.mha.set_fastpath_enabled(True)
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            torch.backends.cudnn.conv.fp32_precision = "tf32"
            torch.backends.cudnn.benchmark = True
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                with execution_policy(EXACT_GELU):
                    self.assertFalse(torch.backends.mha.get_fastpath_enabled())
                    self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "ieee")
                    self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "ieee")
                    self.assertFalse(torch.backends.cudnn.benchmark)
                    raise RuntimeError("fixture")
            self.assertTrue(torch.backends.mha.get_fastpath_enabled())
            self.assertEqual(torch.backends.cuda.matmul.fp32_precision, "tf32")
            self.assertEqual(torch.backends.cudnn.conv.fp32_precision, "tf32")
            self.assertTrue(torch.backends.cudnn.benchmark)
        finally:
            torch.backends.mha.set_fastpath_enabled(previous[0])
            torch.backends.cuda.matmul.fp32_precision = previous[1]
            torch.backends.cudnn.conv.fp32_precision = previous[2]
            torch.backends.cudnn.benchmark = previous[3]


if __name__ == "__main__":
    unittest.main()
