import unittest
import numpy as np
from taxi.hvfhv_scale_analysis import paired_interval


class CorrectedIntervalTests(unittest.TestCase):
    def test_constant_pair_gain(self):
        idx = np.array([[0, 1, 2], [2, 1, 0], [1, 1, 1]])
        r = paired_interval([3, 5, 7], [1, 3, 5], idx)
        self.assertEqual(r["difference"], 2)
        self.assertEqual(r["ci_low"], 2)
        self.assertEqual(r["confidence"], 0.975)
        self.assertTrue(r["supported"])

    def test_corrected_interval_is_wider(self):
        idx = np.random.default_rng(42).integers(0, 20, (10000, 20))
        a = np.arange(20)
        b = np.ones(20) * 8
        raw = paired_interval(a, b, idx, 0.05)
        adj = paired_interval(a, b, idx, 0.025)
        self.assertLessEqual(adj["ci_low"], raw["ci_low"])
        self.assertGreaterEqual(adj["ci_high"], raw["ci_high"])
        zero = paired_interval(a, a, idx)
        self.assertFalse(zero["supported"])


if __name__ == "__main__":
    unittest.main()
