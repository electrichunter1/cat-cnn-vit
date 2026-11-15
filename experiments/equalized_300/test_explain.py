"""Check signed occlusion, finite map guards and native-logit equivalence."""
import unittest

import numpy as np
import torch
from torch import nn

from models.execution import EXACT_GELU, execution_policy
from .explain import gradcam, map_flags, parity, patch_occlusion, rollout
from .models import make_model


class PixelModel(nn.Module):
    def forward(self, x):
        margin = x[:, 0, 0, 0] - x[:, 0, 0, -1]
        return torch.stack((torch.zeros_like(margin), margin), dim=1)


class ExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_occlusion_sign_and_row_major_grid(self):
        x = torch.zeros((1, 3, 32, 32))
        x[0, 0, 0, 0] = x[0, 0, 0, -1] = 2.
        model = PixelModel().eval()
        delta, logits = patch_occlusion(model, x, model(x), batch_size=3)
        self.assertEqual(tuple(delta.shape), (2, 2))
        self.assertGreater(float(delta[0, 0]), 0.)
        self.assertLess(float(delta[0, 1]), 0.)
        self.assertEqual(delta[1].tolist(), [0., 0.])
        self.assertEqual(tuple(logits.shape), (2, 2, 2))

    def test_constant_nonfinite_and_parity_guards(self):
        values = np.array([[[1., 1.]], [[-1., 1.]]])
        self.assertEqual(map_flags(values)["constant"], [True, False])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            map_flags(np.array([[[np.nan]]]))
        with self.assertRaisesRegex(ValueError, "Replay differs"):
            parity(torch.tensor([[0., 1.]]), torch.tensor([[1., 0.]]))

    def test_rollout_all_transformer_families(self):
        x = torch.rand((1, 3, 224, 224))
        for arch in ("vit128", "vit256", "convstem_vit128", "deit_tiny"):
            with self.subTest(arch=arch), execution_policy(EXACT_GELU):
                model = make_model(arch).eval()
                heat, observed = rollout(model, arch, x)
                with torch.no_grad():
                    native = model(x)
                self.assertEqual(tuple(heat.shape), (1, 14, 14))
                self.assertTrue(bool(torch.isfinite(heat).all()))
                self.assertAlmostEqual(float(heat.sum()), 1., places=5)
                parity(native, observed)

    def test_gradcam_last_spatial_features(self):
        x = torch.rand((1, 3, 224, 224))
        for arch in ("cnn32", "cnn64", "cnn128", "resnet18_half", "efficientnet_b0"):
            with self.subTest(arch=arch):
                model = make_model(arch).eval()
                heat, observed, spatial_layer = gradcam(model, arch, x)
                with torch.no_grad():
                    native = model(x)
                self.assertEqual(spatial_layer, "stages" if arch == "resnet18_half" else "features")
                self.assertTrue(bool((heat >= 0).all()))
                self.assertEqual(heat.ndim, 3)
                parity(native, observed)


if __name__ == "__main__":
    unittest.main()
