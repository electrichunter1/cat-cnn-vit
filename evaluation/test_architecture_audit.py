"""Executable structural checks for the saved CNN and ViT baselines.

Run from the repository root:
    python -m unittest evaluation.test_architecture_audit -v

These checks examine connectivity and software behavior. They do not establish
good recognition, localization, calibration, or out-of-distribution performance.
No saved checkpoint is changed. Evidence uses deterministic CPU inputs.
"""

import copy
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

from data.cat_data import NORMALIZE_MEAN, NORMALIZE_STD, build_transform
from training.train import load_checkpoint, run_epoch


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    name: ROOT / "runs" / f"{name}_all_100808_images_seed42_20261014" / "best.pt"
    for name in ("cnn", "vit")
}
EVIDENCE = {}


def synthetic(seed=283):
    return torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(seed))


def patch_sums(image_map):
    return image_map.reshape(8, 16, 8, 16).sum((1, 3))


class ArchitectureAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        cls.models = {}
        for name, path in CHECKPOINTS.items():
            model, checkpoint = load_checkpoint(path, torch.device("cpu"))
            cls.models[name] = model
            EVIDENCE.setdefault(name, {}).update({
                "checkpoint": str(path.relative_to(ROOT)),
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "selected_epoch": checkpoint["epoch"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "model_config": checkpoint["model_config"],
            })

    def test_full_rectangular_photo_reaches_all_four_input_corners(self):
        # Four unique corner landmarks would be discarded by a center crop of
        # this 256×128 photo. Whole-image resize preserves all four.
        pixels = np.full((128, 256, 3), 127, dtype=np.uint8)
        colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))
        regions = ((slice(0, 24), slice(0, 48)),
                   (slice(0, 24), slice(-48, None)),
                   (slice(-24, None), slice(0, 48)),
                   (slice(-24, None), slice(-48, None)))
        for region, color in zip(regions, colors):
            pixels[region] = color
        photo = Image.fromarray(pixels)
        transform = build_transform(128, training=False)
        tensor = transform(photo)
        self.assertEqual(tuple(tensor.shape), (3, 128, 128))
        mean = torch.tensor(NORMALIZE_MEAN)
        std = torch.tensor(NORMALIZE_STD)
        for (y, x), color in zip(((4, 4), (4, 123), (123, 4), (123, 123)), colors):
            expected = (torch.tensor(color) / 255 - mean) / std
            torch.testing.assert_close(tensor[:, y, x], expected)
        self.assertFalse(any(isinstance(op, (transforms.CenterCrop,
                                            transforms.RandomCrop,
                                            transforms.RandomResizedCrop))
                             for op in transform.transforms))
        torch.testing.assert_close(tensor, transform(photo), rtol=0, atol=0)
        EVIDENCE["preprocessing"] = {
            "source_photo_size_wh": [256, 128], "model_input_chw": [3, 128, 128],
            "distinct_corner_landmarks_preserved": 4,
            "center_crop_present": False, "evaluation_transform_repeatable": True,
            "aspect_ratio_stretched": True,
        }

    def test_vit_tiles_every_pixel_and_includes_class_token(self):
        model = self.models["vit"]
        x = synthetic()
        layer = model.patch_embedding
        with torch.no_grad():
            convolution_tokens = layer(x).flatten(2).transpose(1, 2)
            unfolded = F.unfold(x, kernel_size=16, stride=16).transpose(1, 2)
            explicit_tokens = F.linear(unfolded, layer.weight.flatten(1), layer.bias)
        torch.testing.assert_close(convolution_tokens, explicit_tokens,
                                   rtol=1e-5, atol=1e-5)
        observed = {}
        first_hook = model.encoder[0].register_forward_pre_hook(
            lambda _, args: observed.update(encoder_input=args[0].detach().clone()))
        last_hook = model.encoder.register_forward_hook(
            lambda _, __, output: observed.update(encoder_output=output.detach().clone()))
        try:
            with torch.no_grad():
                logits = model(x)
        finally:
            first_hook.remove()
            last_hook.remove()
        self.assertEqual(tuple(convolution_tokens.shape), (1, 64, 128))
        self.assertEqual(tuple(observed["encoder_input"].shape), (1, 65, 128))
        torch.testing.assert_close(observed["encoder_input"][:, 1:],
                                   convolution_tokens + model.position_embedding[:, 1:])
        torch.testing.assert_close(observed["encoder_input"][:, :1],
                                   model.class_token + model.position_embedding[:, :1])
        with torch.no_grad():
            expected_logits = model.head(model.norm(observed["encoder_output"][:, 0]))
        torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
        EVIDENCE["vit"].update({
            "patch_grid": [8, 8], "patch_pixels": [16, 16],
            "patch_tokens": 64, "encoder_tokens_including_cls": 65,
            "patch_projection_matches_explicit_unfold": True,
            "classifier_uses_updated_cls_token": True,
        })

    def test_vit_individual_patch_perturbations_reach_the_correct_tokens(self):
        model = self.models["vit"]
        x = synthetic()
        perturbed = x.repeat(64, 1, 1, 1)
        for index in range(64):
            row, column = divmod(index, 8)
            perturbed[index, :, row * 16:(row + 1) * 16,
                      column * 16:(column + 1) * 16] += 0.3
        with torch.no_grad():
            # Keep batch shapes identical: convolution kernels may accumulate
            # floats differently for B=1 versus B=64, without any connectivity.
            initial = model.patch_embedding(x.repeat(64, 1, 1, 1)).flatten(2).transpose(1, 2)
            changed = model.patch_embedding(perturbed).flatten(2).transpose(1, 2)
        changed_tokens = (changed - initial).abs().amax(2) > 1e-6
        torch.testing.assert_close(changed_tokens, torch.eye(64, dtype=torch.bool))
        EVIDENCE["vit"]["isolated_perturbations_reach_exactly_their_patch_token"] = 64

    def test_both_saved_models_react_to_all_64_patch_perturbations(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                x = synthetic()
                perturbed = x.repeat(64, 1, 1, 1)
                for index in range(64):
                    row, column = divmod(index, 8)
                    perturbed[index, :, row * 16:(row + 1) * 16,
                              column * 16:(column + 1) * 16] += 0.3
                with torch.no_grad():
                    initial_logits, changed_logits = model(x), model(perturbed)
                margin_delta = ((changed_logits[:, 1] - changed_logits[:, 0])
                                - (initial_logits[:, 1] - initial_logits[:, 0]))
                self.assertTrue(torch.isfinite(margin_delta).all())
                self.assertEqual(int((margin_delta.abs() > 1e-7).sum()), 64)
                EVIDENCE[name]["single_patch_margin_perturbation"] = {
                    "input": "seed-283 synthetic normal tensor",
                    "perturbation": "+0.3 in normalized space in each 16x16 patch separately",
                    "patches_with_absolute_margin_change_gt_1e-7": 64,
                    "absolute_margin_change_min": margin_delta.abs().min().item(),
                    "absolute_margin_change_max": margin_delta.abs().max().item(),
                    "signed_margin_changes_row_major": margin_delta.tolist(),
                }

    def test_exterior_matters_while_middle_16_by_16_is_identical(self):
        x = synthetic()
        changed = -x
        changed[:, :, 56:72, 56:72] = x[:, :, 56:72, 56:72]
        self.assertTrue(torch.equal(x[:, :, 56:72, 56:72], changed[:, :, 56:72, 56:72]))
        for name, model in self.models.items():
            with self.subTest(model=name), torch.no_grad():
                initial, perturbed = model(x), model(changed)
                delta = (perturbed - initial).abs().max().item()
                self.assertGreater(delta, 1e-5)
                EVIDENCE[name]["identical_center_16x16_changed_exterior"] = {
                    "center_yx_slice": [56, 72], "center_identical": True,
                    "max_absolute_logit_change": delta,
                }

    def test_gradient_connectivity_reaches_all_64_regions(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                model.zero_grad(set_to_none=True)
                x = synthetic().requires_grad_(True)
                logits = model(x)
                gradient, = torch.autograd.grad(logits[0, 1] - logits[0, 0], x)
                magnitude = patch_sums(gradient.abs().sum((0, 1)))
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertEqual(int((magnitude > 0).sum()), 64)
                EVIDENCE[name]["input_gradient_connectivity"] = {
                    "target": "cat logit minus not-cat logit",
                    "patches_with_nonzero_absolute_gradient_sum": 64,
                    "minimum_patch_absolute_gradient_sum": magnitude.min().item(),
                    "scope": "one seeded synthetic input; connectivity, not semantic localization",
                }

    def test_cnn_preserves_full_spatial_grid_then_averages_it(self):
        model = self.models["cnn"]
        sizes = []
        hooks = [layer.register_forward_hook(
            lambda _, __, output: sizes.append(list(output.shape)))
            for layer in model.features if isinstance(layer, nn.MaxPool2d)]
        try:
            with torch.no_grad():
                model(synthetic())
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(sizes, [[1, 32, 64, 64], [1, 64, 32, 32], [1, 128, 16, 16]])
        features = model.features(synthetic()).detach().requires_grad_(True)
        logits = model.classifier(features)
        gradient, = torch.autograd.grad(logits[0, 1] - logits[0, 0], features)
        spatial_sum = gradient.abs().sum((0, 1))
        self.assertEqual(int((spatial_sum > 0).sum()), 256)
        EVIDENCE["cnn"].update({
            "after_each_pool_bchw": sizes,
            "last_grid_locations_connected_to_class_margin": 256,
            "last_grid_locations_total": 256,
            "local_receptive_field_pixels": [22, 22],
            "last_grid_stride_pixels": 8,
            "global_average_pooling": True,
        })

    def test_real_training_loop_updates_both_models_and_eval_freezes_them(self):
        # Work only on in-memory copies; the trained baselines stay unchanged.
        images = torch.cat([synthetic(284), synthetic(285)], dim=0)
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 1])), batch_size=2)
        for name, original in self.models.items():
            with self.subTest(model=name):
                torch.manual_seed(283)
                model = copy.deepcopy(original)
                before = {key: value.detach().clone() for key, value in model.state_dict().items()}
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
                train_metrics = run_epoch(model, loader, torch.device("cpu"),
                                          class_weights=torch.ones(2), optimizer=optimizer)
                gradients = [p.grad for p in model.parameters() if p.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                changed_names = [key for key, value in model.named_parameters()
                                 if not torch.equal(value, before[key])]
                self.assertGreater(len(changed_names), 0)
                self.assertTrue(model.training)
                after_training = {key: value.detach().clone() for key, value in model.state_dict().items()}
                eval_metrics = run_epoch(model, loader, torch.device("cpu"))
                self.assertFalse(model.training)
                self.assertTrue(all(torch.equal(value, after_training[key])
                                    for key, value in model.state_dict().items()))
                self.assertTrue(np.isfinite([train_metrics["loss"], eval_metrics["loss"]]).all())
                EVIDENCE[name]["one_synthetic_training_batch"] = {
                    "all_parameter_gradients_finite": True,
                    "parameter_tensors_changed": len(changed_names),
                    "parameter_tensors_total": len(list(model.parameters())),
                    "train_loss": train_metrics["loss"],
                    "evaluation_changes_no_parameters_or_buffers": True,
                    "saved_checkpoint_changed": False,
                }

    def test_reload_and_evaluation_are_deterministic(self):
        x = synthetic()
        for name, original in self.models.items():
            with self.subTest(model=name):
                restored, checkpoint = load_checkpoint(CHECKPOINTS[name], torch.device("cpu"))
                with torch.no_grad():
                    first, second, reloaded = original(x), original(x), restored(x)
                torch.testing.assert_close(first, second, rtol=0, atol=0)
                torch.testing.assert_close(first, reloaded, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(reloaded).all())
                self.assertEqual(tuple(reloaded.shape), (1, 2))
                self.assertEqual(checkpoint["class_to_idx"], {"not_cat": 0, "cat": 1})
                self.assertFalse(restored.training)
                self.assertEqual(hashlib.sha256(CHECKPOINTS[name].read_bytes()).hexdigest(),
                                 EVIDENCE[name]["checkpoint_sha256"])
                self.assertTrue(all(not layer.training for layer in restored.modules()
                                    if isinstance(layer, (nn.Dropout, nn.BatchNorm2d))))
                EVIDENCE[name]["checkpoint_reload"] = {
                    "bitwise_identical_cpu_logits": True,
                    "eval_dropout_and_batchnorm_disabled": True,
                    "logits": reloaded.tolist(), "class_order": ["not_cat", "cat"],
                }


def write_evidence(result):
    folder = ROOT / "reports" / "interpretability_20261028"
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "audit_date": "2026-10-28", "device": "cpu", "torch_version": str(torch.__version__),
        "tests_run": result.testsRun, "failures": len(result.failures),
        "errors": len(result.errors), "passed": result.wasSuccessful(),
        "test_scope": "architecture connectivity, deterministic reload and real training/evaluation loop",
        "limitations": [
            "Synthetic perturbations test computational connectivity, not recognition accuracy.",
            "Input gradients and ablations are local diagnostics; no guarantee every pixel matters for every image.",
            "No saved weights were edited and no new full training was performed.",
        ], "evidence": EVIDENCE,
    }
    (folder / "architecture_audit.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ArchitectureAudit)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    write_evidence(outcome)
    raise SystemExit(not outcome.wasSuccessful())
