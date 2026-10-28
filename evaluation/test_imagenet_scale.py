"""Data identity, weighting and coverage checks without ImageNet pixels."""
import hashlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from data.cat_data import build_transform
from data.imagenet128 import CAT_CLASSES, CachedImages, FullCoverageBatches, decode_rgb, freeze_indices, unique_candidates
from training.imagenet_scale import preprocess_batch, weighted_example_loss, probability_metrics, schedule, make_optimizer, train_epoch, make_loader, assert_cuda_execution, load_protocol, checkpoint, evaluate
from training.train import make_model, load_checkpoint
from data.imagenet128_source import REVISION


class ImageNetScaleTests(unittest.TestCase):
    def test_balanced_validation_loss_is_unweighted_cross_entropy(self):
        class Fixed(torch.nn.Module):
            def forward(self, images):
                return images.new_tensor([[1., 0.], [1., 0.]])
        images = torch.zeros(2, 3, 128, 128, dtype=torch.uint8)
        targets = torch.tensor([0, 1])
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(
            images, targets, torch.tensor([10, 20])), batch_size=2)
        # Isolate the metric arithmetic; real CUDA enforcement has its own test.
        with patch("training.imagenet_scale.assert_cuda_execution"):
            result, predictions = evaluate(Fixed(), loader, torch.device("cpu"))
        expected = F.cross_entropy(torch.tensor([[1., 0.], [1., 0.]]), targets)
        self.assertAlmostEqual(result["loss"], float(expected), places=7)
        self.assertEqual(result["images"], 2)
        np.testing.assert_array_equal(predictions["row"], [10, 20])

    def test_cuda_assertions_reject_cpu_model_inputs(self):
        with self.assertRaisesRegex(RuntimeError, "must execute on Windows CUDA"):
            assert_cuda_execution(make_model("cnn"), torch.zeros(1, 3, 128, 128),
                                  torch.zeros(1, dtype=torch.long))

    def test_checkpoint_metadata_reloads_with_weights_only_and_inference_loader(self):
        model = make_model("cnn").eval()
        # This is the real TorchVersion object, not a synthetic plain string.
        config = {"torch": torch.__version__, "nested": {"version": torch.__version__}}
        artifact = checkpoint(model, "cnn", 1, config)
        self.assertIs(type(artifact["training_config"]["torch"]), str)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best.pt"
            torch.save(artifact, path)
            reloaded, data = load_checkpoint(path, torch.device("cpu"))
            self.assertEqual(data["training_config"]["nested"]["version"], str(torch.__version__))
            image = torch.randn(1, 3, 128, 128)
            with torch.no_grad():
                torch.testing.assert_close(model(image), reloaded(image), rtol=0, atol=0)

    def test_unreviewed_protocol_cannot_start_full_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "protocol.json"
            path.write_text(json.dumps({"revision": REVISION, "cat_classes": list(CAT_CLASSES), "approved_for_full_training": False}))
            with self.assertRaisesRegex(ValueError, "review"):
                load_protocol(path, Path(temporary), require_approval=True)

    def test_sampler_covers_every_id_once_and_changes_epoch_order(self):
        targets = np.array([1] * 5 + [0] * 995)
        sampler = FullCoverageBatches(targets, 256)
        first = list(sampler)
        self.assertEqual(sorted(map(len, first)), [250] * 4)
        self.assertEqual(sorted(int(targets[batch].sum()) for batch in first), [1, 1, 1, 2])
        np.testing.assert_array_equal(np.sort(np.concatenate(first)), np.arange(1000))
        self.assertEqual(list(sampler), first)
        sampler.set_epoch(1)
        self.assertNotEqual(list(sampler), first)
        for count in (1, 7, 257, 1001):
            for target in (0, 1):
                batches = list(FullCoverageBatches(np.full(count, target), 256))
                np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(count))
                self.assertLessEqual(max(map(len, batches)), 256)

    def test_four_schedules_and_equal_ten_selection_looks(self):
        for size, epochs, updates in ((1000, 125, 500), (10000, 13, 520), (100000, 10, 3910), (1000000, 10, 39070)):
            count, milestones = schedule(size, 256)
            self.assertEqual(count, epochs)
            self.assertEqual(count * int(np.ceil(size / 256)), updates)
            self.assertEqual(len(milestones), 10)
            self.assertEqual(milestones[-1], epochs)
        self.assertNotIn(10, schedule(1000, 256)[1])
        self.assertIn(10, schedule(10000, 256)[1])

    def test_global_weighted_mean_is_not_batch_weight_normalization(self):
        logits = torch.tensor([[1., 0.], [0., 2.], [2., 0.], [0., 1.]])
        targets = torch.tensor([1, 0, 0, 0])
        weights = torch.tensor([2/3, 2.])
        expected = (F.cross_entropy(logits, targets, reduction="none") * weights[targets]).mean()
        actual = weighted_example_loss(logits, targets, weights)
        torch.testing.assert_close(actual, expected)
        aggregate = (weighted_example_loss(logits[:1], targets[:1], weights) + 3 * weighted_example_loss(logits[1:], targets[1:], weights)) / 4
        torch.testing.assert_close(aggregate, actual)
        wrong = (F.cross_entropy(logits[:1], targets[:1], weight=weights) + 3 * F.cross_entropy(logits[1:], targets[1:], weight=weights)) / 4
        self.assertGreater(abs(float(wrong - actual)), 0.01)

    def test_exact_pixel_dedup_rejects_label_conflicts_and_cross_split(self):
        identities = [0, 0, 1, 1, 2]
        hashes = np.array([list(hashlib.sha256(bytes([i])).digest()) for i in identities], dtype=np.uint8)
        labels = np.array([281, 0, 0, 0, 281])
        kept, audit = unique_candidates(labels, hashes, hashes[4:5])
        np.testing.assert_array_equal(kept, [2])
        self.assertEqual(audit["duplicate_rows"], 2)
        self.assertEqual(audit["conflicting_binary_hash_groups"], 1)
        self.assertEqual(audit["cross_split_hash_groups_excluded"], 1)

    def test_frozen_million_pool_is_unique_nested_and_has_all_breeds(self):
        labels = np.concatenate([*(np.full(1200, i, dtype=np.int16) for i in CAT_CLASSES), np.zeros(996000, dtype=np.int16)])
        test = np.concatenate([*(np.full(50, i, dtype=np.int16) for i in CAT_CLASSES), np.zeros(500, dtype=np.int16)])
        frozen = freeze_indices(labels, np.arange(len(labels)), test, np.arange(len(test)))
        for size in (1000, 10000, 100000, 1000000):
            chosen = frozen[f"train_{size}"]
            self.assertEqual(len(np.unique(chosen)), size)
            self.assertFalse(np.isin(chosen, frozen["validation"]).any())
            for category in CAT_CLASSES:
                self.assertEqual(int((labels[chosen] == category).sum()), size // 1000)
        for small, large in ((1000, 10000), (10000, 100000), (100000, 1000000)):
            self.assertTrue(np.isin(frozen[f"train_{small}"], frozen[f"train_{large}"]).all())
        self.assertEqual(len(frozen["balanced_test"]), 500)

    def test_cache_is_nchw_and_worker_pickle_drops_open_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pixels = np.arange(2 * 3 * 128 * 128, dtype=np.uint8).reshape(2, 3, 128, 128)
            np.save(folder / "train-images.npy", pixels)
            np.save(folder / "train-labels.npy", np.array([281, 0], dtype=np.int64))
            dataset = CachedImages(folder, "train", np.array([1, 0]))
            image, target, row = dataset[0]
            self.assertEqual((tuple(image.shape), target, row), ((3, 128, 128), 0, 1))
            image.zero_()
            np.testing.assert_array_equal(np.load(folder / "train-images.npy")[1], pixels[1])
            restored = pickle.loads(pickle.dumps(dataset))
            self.assertIsNone(restored.images)
            torch.testing.assert_close(restored[1][0], torch.from_numpy(pixels[0]))
            with self.assertRaises(ValueError):
                CachedImages(folder, "train", np.array([-1]))
            dataset.close(); restored.close()

    def test_eval_preprocessing_matches_original_normalization(self):
        pixels = np.random.default_rng(42).integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        expected = build_transform(128, training=False)(image)
        raw = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
        actual = preprocess_batch(raw, torch.device("cpu"))[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
        out = io.BytesIO(); image.save(out, format="PNG")
        decoded, digest = decode_rgb({"bytes": out.getvalue()})
        np.testing.assert_array_equal(decoded, pixels)
        self.assertEqual(digest.tobytes(), hashlib.sha256(np.ascontiguousarray(pixels.transpose(2, 0, 1)).tobytes()).digest())

    def test_metrics_use_actual_argmax_when_softmax_rounds_to_half(self):
        result = probability_metrics(np.array([1, 0]), np.array([.5, .5]), np.array([1, 0]))
        self.assertEqual(result["balanced_accuracy"], 1.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA-specific optimizer verification")
    def test_fused_optimizer_matches_reference_and_keeps_tensor_state_cuda(self):
        reference = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            reference.weight.copy_(torch.tensor([[1.], [-1.]]))
        current = torch.nn.Linear(1, 2, bias=False).cuda()
        current.load_state_dict(reference.state_dict())
        cpu = torch.optim.AdamW(reference.parameters(), lr=3e-4, weight_decay=1e-4)
        gpu = make_optimizer(current, 3e-4, 1e-4)
        reference.weight.grad = torch.tensor([[.1], [-.2]])
        current.weight.grad = reference.weight.grad.cuda()
        cpu.step(); gpu.step()
        torch.testing.assert_close(current.weight.cpu(), reference.weight, rtol=0, atol=1e-7)
        assert_cuda_execution(current, torch.ones(1, 1, device="cuda"), torch.zeros(1, dtype=torch.long, device="cuda"), gpu)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA-specific full pipeline smoke")
    def test_both_architectures_take_real_cuda_bf16_updates_and_cover_ids(self):
        class Toy(torch.utils.data.Dataset):
            def __init__(self):
                self.indices = np.arange(4)
                self.targets = np.array([0, 0, 0, 1])
                self.images = torch.randint(0, 256, (4, 3, 128, 128), dtype=torch.uint8)
            def __len__(self): return 4
            def __getitem__(self, index): return self.images[index], int(self.targets[index]), index
        for name in ("cnn", "vit"):
            with self.subTest(model=name):
                model = make_model(name).cuda()
                before = next(model.parameters()).detach().clone()
                optimizer = make_optimizer(model, 3e-4, 1e-4)
                result = train_epoch(model, make_loader(Toy(), 4, 0, training=True), torch.device("cuda"), optimizer,
                                     torch.tensor([2/3, 2.], device="cuda"), precision="bf16", epoch=1, seed=42)
                self.assertEqual(result["optimizer_steps"], 1)
                self.assertEqual(result["unique_ids_visited"], 4)
                self.assertTrue(result["coverage_complete"])
                self.assertFalse(torch.equal(before, next(model.parameters())))


if __name__ == "__main__":
    unittest.main()
