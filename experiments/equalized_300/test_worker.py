"""Check model equivalence, fixed inventory, historical batching and saved state."""

import ast
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torchvision.models import efficientnet_b0
from torchvision.models.resnet import BasicBlock

from data.imagenet128 import FullCoverageBatches
from models.cat_CNN import CatCNN
from models.cat_ViT import CatViT
from .data import read
from .inventory import config, grid, LOOKS
from .models import make_model
from .worker import ROOT, atomic_torch, rng_state, restore_rng, seed_all


class InventoryTests(unittest.TestCase):
    def test_grid_covers_every_cell_once(self):
        cells = grid()
        self.assertEqual(len(cells), 54)
        self.assertEqual(len({c["name"] for c in cells}), 54)
        self.assertEqual(len([c for c in cells if c["architecture"] not in ("deit_tiny", "efficientnet_b0")]), 42)
        self.assertEqual(len(LOOKS), 40)
        self.assertEqual({(c["epochs"], c["seed"], c["batch_size"], c["image_size"]) for c in cells},
                         {(300, 42, 64, 224), (300, 123, 64, 224)})

    def test_out_of_grid_configuration_rejected(self):
        for args in (("cnn32", 20000, 42), ("cnn32", 5000, 0), ("other", 5000, 42)):
            with self.assertRaises(ValueError):
                config(*args)

    def test_original_sampling_order_is_preserved(self):
        with np.load(ROOT / "reports/efficientnet_data_scaling_20261029/folds.npz") as f:
            folds = {k: f[k] for k in f.files}
        member = ROOT / "reports/subset_architecture_hpo_20261029/membership"
        ids = np.load(member / "selected-ids.npy")
        classes = np.load(member / "selected-source-labels.npy")
        for n in (5000, 10000, 19994):
            raw_ids = folds[f"train_{n}"]
            y = np.isin(classes[np.searchsorted(ids, raw_ids)], range(281, 286)).astype(np.int64)
            for seed in (42, 123):
                name = f"efficientnet_b0_n{n}_seed{seed}_long300"
                path = ROOT / "reports/long_horizon_vit_20261029/run-metadata" / name / "history.jsonl"
                import json
                reference = [json.loads(line) for line in path.read_text().splitlines()]
                sampler = FullCoverageBatches(y, 64, seed=seed)
                for epoch in (1, 20, 300):
                    sampler.set_epoch(epoch - 1)
                    batches = list(sampler)
                    indices = np.concatenate(batches)
                    self.assertEqual(len(indices), n)
                    self.assertEqual(len(np.unique(indices)), n)
                    digest = hashlib.sha256(raw_ids[indices].astype("<i8").tobytes()).hexdigest()
                    self.assertEqual(digest, reference[epoch - 1]["training_ID_order_sha256"])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        path = ROOT / "reports/subset_architecture_hpo_20261029/experiment.py.txt"
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        # Execute only the three pure model definitions, with explicit imports;
        # never import the historical CUDA runner or execute its entry point.
        selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                    and node.name in {"WideCNN", "HalfResnet18", "model_for"}]
        scope = {"nn": nn, "CatCNN": CatCNN, "CatViT": CatViT,
                 "BasicBlock": BasicBlock, "efficientnet_b0": efficientnet_b0}
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
        cls.reference = staticmethod(scope["model_for"])

    def test_portable_factories_match_historical_state_and_forward(self):
        x = torch.randn(2, 3, 224, 224)
        for name in ("cnn32", "cnn64", "cnn128", "resnet18_half", "vit128", "vit256", "convstem_vit128", "efficientnet_b0"):
            with self.subTest(architecture=name):
                torch.manual_seed(11)
                old = self.reference(name, 224).eval()
                torch.manual_seed(11)
                new = make_model(name).eval()
                self.assertEqual(list(old.state_dict()), list(new.state_dict()))
                for k, value in old.state_dict().items():
                    self.assertTrue(torch.equal(value, new.state_dict()[k]), k)
                with torch.inference_mode():
                    torch.testing.assert_close(old(x), new(x), rtol=0, atol=0)


class StateTests(unittest.TestCase):
    def test_atomic_model_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "model.pt"
            state = {"model": {"weight": torch.ones(2, 3)}, "epoch": 300}
            atomic_torch(p, state)
            actual = torch.load(p, map_location="cpu", weights_only=False)
            self.assertEqual(actual["epoch"], 300)
            torch.testing.assert_close(actual["model"]["weight"], state["model"]["weight"])
            p.with_name(p.name + ".partial").write_bytes(b"interrupted")
            with self.assertRaises(RuntimeError):
                atomic_torch(p, state)

    def test_rng_restore_repeats_next_random_draws(self):
        seed_all(42)
        generator = torch.Generator().manual_seed(100042)
        state = rng_state(torch.device("cpu"), generator)
        expected = (torch.rand(3), torch.rand(3, generator=generator), np.random.random(3))
        restore_rng(state, torch.device("cpu"), generator)
        actual = (torch.rand(3), torch.rand(3, generator=generator), np.random.random(3))
        torch.testing.assert_close(expected[0], actual[0], rtol=0, atol=0)
        torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=0)
        np.testing.assert_array_equal(expected[2], actual[2])


if __name__ == "__main__":
    unittest.main()
