"""Offline smoke and regression tests, all inputs synthetic."""

from pathlib import Path
import hashlib
import unittest

import numpy as np
import torch

from pcnet import distribution_features, load_model, prepare
from pcnet.features import group_changes
from pcnet.model import balance, consistency, contrast


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_weights(self):
        root = Path(__file__).resolve().parents[1]
        for row in (root / "weights/SHA256SUMS").read_text().splitlines():
            digest, filename = row.split()
            self.assertEqual(hashlib.sha256((root / filename).read_bytes()).hexdigest(),
                             digest)

    def test_temporal_direction(self):
        p = np.ones((2, 2, 3, 2, 3), np.float32)
        p[:, :, 0] = 0.5
        p[:, :, 2] = 4
        p[1, :, 1] = 0.125
        kl = np.zeros((2, 2, 3))
        _, x = distribution_features("urban", p, kl=kl)
        _, y = distribution_features("urban", p[::-1].copy(), kl=kl)
        self.assertTrue((x > 0).any())
        np.testing.assert_allclose(x, -y)

    def test_groups(self):
        x = np.broadcast_to(np.arange(13)[None, :, None, None], (2, 13, 1, 1))
        expected = np.tile([0.5, 2.5, 4, 5.5, 7.5, 9, 10.5, 12], 2)
        np.testing.assert_equal(group_changes(x).ravel(), expected)

    def test_signs(self):
        x = torch.ones(1, 2, 8, 1, 1)
        x[:, 1] *= -1
        feats = consistency(x)
        self.assertEqual(feats.shape[1], 12)
        self.assertEqual(feats[0, -4:, 0, 0].tolist(), [0, 0, 2, -1])

    def test_neighborhood_and_balance(self):
        p = torch.full((1, 1, 9, 9), 0.5)
        self.assertTrue((contrast(p, 7) == 0).all())
        z = torch.tensor([[[[-2.0, -0.2, 0.0, 0.1, 2.0]]]])
        scores = torch.ones(1, 2, 1, 5)
        delta = balance(scores, z)
        self.assertEqual(delta[0, 0, 0, [0, 4]].tolist(), [0, 0])
        self.assertGreater(delta[0, 0, 0, 2].item(), 0)
        self.assertLess(delta[0, 0, 0, 3].item(), 0)
        torch.testing.assert_close(delta.sum(), torch.tanh(torch.tensor(1.0)))

    @torch.inference_mode()
    def test_models(self):
        for ds, side in (("urban", 128), ("siwo", 112)):
            obs = np.full((2, side, side), -12.0, np.float32)
            bands = np.zeros((16, side, side), np.float32)
            water = np.full((side, side), 60, np.float32)
            water[:, :side // 3] = 61
            water[-1, -1] = np.nan
            x = prepare(ds, obs, obs - 3, np.ones_like(obs), bands, water)
            for seed in (42, 43):
                m = load_model(ds, seed)
                self.assertEqual(sum(p.numel() for p in m.core.parameters()), 1824505)
                self.assertEqual(sum(p.numel() for p in m.correction.parameters()), 2298)
                y = m(*x)
                self.assertTrue(y.probability.isfinite().all())
                torch.testing.assert_close(y.flood,
                                           (y.probability > 0.5) & ~(x[-1] > 60))
                outside = (y.initial < 0.25) | (y.initial > 0.75)
                torch.testing.assert_close(y.initial[outside], y.probability[outside])


if __name__ == "__main__":
    unittest.main()
