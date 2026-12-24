import unittest
import json
from pathlib import Path
import numpy as np
from taxi.hvfhv_balanced_data import integer_quotas
from taxi.hvfhv_model import load_pools, arrivals


class FixedDistributionTests(unittest.TestCase):
    def test_quota_integer_total_support_and_determinism(self):
        n = np.array([[[1000, 3, 0], [70, 1, 1]], [[8, 7, 10], [11, 12, 13]]])
        q = integer_quotas(n, 1000)
        self.assertEqual(q.sum(), 1000)
        self.assertEqual(q.dtype.kind, "i")
        self.assertTrue(np.all(q[n > 0] >= 1))
        self.assertTrue(np.all(q[n == 0] == 0))
        np.testing.assert_equal(q, integer_quotas(n, 1000))
        with self.assertRaises(ValueError):
            integer_quotas(n, 2)

    def test_nested_training_fixed_shares_and_common_arrivals(self):
        root = Path(__file__).resolve().parents[1]
        a = load_pools(root / "data/hvfhv_balanced/2024-01_pools.npz")
        b = load_pools(root / "data/hvfhv_balanced/control/2024-01_pools.npz")
        v = load_pools(root / "data/hvfhv_balanced/2024-02_pools.npz")
        self.assertEqual(int(a["lengths"].sum()), 10000)
        self.assertEqual(int(b["lengths"].sum()), 1000)
        self.assertEqual(int(v["lengths"].sum()), 2000)
        self.assertEqual(a["counts"].shape[-1], 3)
        np.testing.assert_equal(a["od_counts"], 10 * b["od_counts"])
        np.testing.assert_equal(v["od_counts"], 2 * b["od_counts"])
        np.testing.assert_equal(a["counts"], b["counts"])
        np.testing.assert_equal(a["counts"], v["counts"])
        ids = lambda p: set(p["row_id"][p["row_id"] >= 0].tolist())
        self.assertTrue(ids(b) < ids(a))
        c = json.loads((root / "configs/hvfhv_balanced.json").read_text())
        for s in c["arrival_scenarios"]:
            qa = arrivals(a["counts"], a["counts"].mean(), s, c["arrival_cap"])
            qb = arrivals(v["counts"], a["counts"].mean(), s, c["arrival_cap"])
            np.testing.assert_equal(qa, qb)


if __name__ == "__main__":
    unittest.main()
