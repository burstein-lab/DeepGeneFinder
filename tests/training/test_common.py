"""Tests for gene_finder.training.common: ModelEMA (weight exponential moving average) and set_seed."""

import random
import unittest

import numpy as np
import torch
import torch.nn as nn

from gene_finder.training.common import ModelEMA, set_seed


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(8, 8), nn.GroupNorm(2, 8), nn.Linear(8, 2))


class TestModelEMA(unittest.TestCase):
    def test_rejects_invalid_decay(self):
        for bad in (0.0, 1.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                ModelEMA(_model(), decay=bad)

    def test_shadow_only_floats(self):
        m = _model()
        ema = ModelEMA(m)
        self.assertTrue(all(m.state_dict()[k].is_floating_point() for k in ema.shadow))

    def test_update_moves_shadow_toward_live(self):
        m = _model()
        ema = ModelEMA(m, decay=0.9, warmup=False)
        before = ema.shadow["0.weight"].clone()
        with torch.no_grad():
            m[0].weight.add_(1.0)
        ema.update(m)
        # new = 0.9*old + 0.1*live  ->  moved by 0.1 * (live - old)
        moved = (ema.shadow["0.weight"] - before).abs().mean().item()
        self.assertAlmostEqual(moved, 0.1, places=5)
        self.assertEqual(ema.num_updates, 1)

    def test_warmup_tracks_faster_early(self):
        m = _model()
        ema = ModelEMA(m, decay=0.999, warmup=True)
        # before any update: effective decay = min(0.999, 1/10) = 0.1, not 0.999
        self.assertLess(ema._current_decay(), 0.999)

    def test_state_dict_for_is_a_snapshot(self):
        """A saved EMA state (two_phase's best_state) must not follow later update() calls."""
        m = _model()
        ema = ModelEMA(m, decay=0.5, warmup=False)
        best = ema.state_dict_for(m)
        before = {k: v.clone() for k, v in best.items()}
        with torch.no_grad():
            m[0].weight.add_(2.0)
        ema.update(m)
        for k in before:
            self.assertTrue(torch.equal(best[k], before[k]), k)


class TestSetSeed(unittest.TestCase):
    def test_torch_reproducibility(self):
        set_seed(123)
        a = torch.rand(10)
        set_seed(123)
        self.assertTrue(torch.equal(a, torch.rand(10)))

    def test_numpy_reproducibility(self):
        set_seed(99)
        a = np.random.rand(10)
        set_seed(99)
        np.testing.assert_array_equal(a, np.random.rand(10))

    def test_python_random_reproducibility(self):
        set_seed(42)
        a = [random.random() for _ in range(10)]
        set_seed(42)
        self.assertEqual(a, [random.random() for _ in range(10)])

    def test_different_seeds_differ(self):
        set_seed(1)
        a = torch.rand(10)
        set_seed(2)
        self.assertFalse(torch.equal(a, torch.rand(10)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
