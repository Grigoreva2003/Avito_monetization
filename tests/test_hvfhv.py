import unittest
import numpy as np
from taxi.hvfhv_model import solve_empirical_dp, simulate_batch, make_fields


class EmpiricalTests(unittest.TestCase):
    def test_exact_tiny_bellman_and_nested_menus(self):
        # One zone, deterministic offers. A one-minute job gives 2, a two-minute job gives 5.
        menu = {
            "duration": np.array([[[[1, 2]]]]),
            "distance": np.ones((1, 1, 1, 2), dtype=int),
            "destination": np.zeros((1, 1, 1, 2), dtype=int),
            "reward": np.array([[[[2.0, 5.0]]]]),
        }
        q = np.ones((1, 1))
        a = solve_empirical_dp(menu, q, 3, 3, 1)
        b = solve_empirical_dp(menu, q, 3, 3, 2)
        self.assertEqual(a[3, 3, 0], 6)
        self.assertEqual(b[3, 3, 0], 7)
        self.assertTrue(np.all(b >= a))
        self.assertEqual(a[3, 0, 0], 0)

    def test_resources_pairing_and_zero_continuation(self):
        c = {"horizon_minutes": 5, "distance_budget_km": 4, "start_zone": 0, "pickup_minutes": 1}
        shape = (2, 5, 1, 2)
        f = {
            k: np.full(shape, v, dtype=float if k in ["reward", "pay", "km"] else int)
            for k, v in [
                ("duration", 2),
                ("distance", 2),
                ("destination", 0),
                ("reward", 3),
                ("pay", 4),
                ("km", 1.5),
            ]
        }
        f["day"] = np.zeros(2, dtype=int)
        f["replica"] = np.arange(2)
        present = np.ones((2, 5, 1), dtype=bool)
        v = np.zeros((6, 5, 1))
        dp = simulate_batch(f, present, c, 2, "dp", [0], v)
        first = simulate_batch(f, present, c, 1, "all", [0])
        for key in dp:
            np.testing.assert_equal(dp[key], first[key])
        np.testing.assert_equal(dp["reward"], [[6, 6]])
        np.testing.assert_equal(dp["distance_rounded"], [[4, 4]])
        np.testing.assert_equal(
            dp["waiting_minutes"] + dp["passenger_minutes"] + dp["pickup_minutes"], 5
        )
        self.assertFalse(dp["time_violation"].any())
        self.assertFalse(dp["distance_violation"].any())

    def test_invalid_offer_and_unprofitable_choice(self):
        c = {"horizon_minutes": 1, "distance_budget_km": 1, "start_zone": 0, "pickup_minutes": 0}
        f = {
            k: np.array([[[v]]])
            for k, v in [
                ("duration", [2, 1]),
                ("distance", [1, 1]),
                ("destination", [0, 0]),
                ("reward", [100, -1]),
                ("pay", [100, 0]),
                ("km", [1, 1]),
            ]
        }
        f["day"] = np.array([0])
        f["replica"] = np.array([0])
        v = np.zeros((2, 2, 1))
        m = simulate_batch(f, np.ones((1, 1, 1), bool), c, 2, "dp", [1], v)
        self.assertEqual(m["reward"][0, 0], 0)
        self.assertEqual(m["rides"][0, 0], 0)

    def test_tuple_sampling_and_seed_reproducibility(self):
        c = {
            "horizon_minutes": 60,
            "max_menu_size": 3,
            "simulation_seed": 42,
            "pickup_km": 1,
            "pickup_minutes": 5,
            "cost_per_km_usd": 0.4,
        }
        p = {
            "counts": np.array([[[20]]]),
            "lengths": np.array([[[2]]]),
            "km": np.array([[[[1.0, 4.0]]]]),
            "minutes": np.array([[[[3.0, 9.0]]]]),
            "pay": np.array([[[[5.0, 12.0]]]]),
            "destination": np.zeros((1, 1, 1, 2), int),
            "row_id": np.array([[[[10, 20]]]]),
        }
        f = make_fields(p, c, 2, 3)
        g = make_fields(p, c, 2, 3)
        for key in f:
            np.testing.assert_equal(f[key], g[key])
        np.testing.assert_equal(f["pay"], np.where(f["row_id"] == 10, 5.0, 12.0))
        np.testing.assert_equal(f["duration"], np.where(f["row_id"] == 10, 8, 14))
        np.testing.assert_allclose(f["reward"], f["pay"] - 0.4 * f["km"])


class SampleProtocolTests(unittest.TestCase):
    def test_published_sample_sizes_and_strata(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        c = json.loads((root / "configs/hvfhv_2024.json").read_text())
        self.assertEqual(list(c["months"].values()), ["2024-01", "2024-02", "2024-03"])
        for month, n in c["month_sample_sizes"].items():
            with np.load(root / "data/hvfhv_small" / f"{month}_pools.npz") as p:
                self.assertEqual(int(p["lengths"].sum()), n)
                self.assertTrue(np.all(p["lengths"] > 0))
                ids = np.concatenate(
                    [
                        p["row_id"][0, h, z, : int(p["lengths"][0, h, z])]
                        for h in range(8)
                        for z in range(5)
                    ]
                )
                self.assertEqual(len(np.unique(ids)), n)
        self.assertEqual(len(c["continuation_scales"]), len(c["threshold_per_minute"]))
        self.assertEqual(len(c["continuation_scales"]), len(c["threshold_per_km"]))


if __name__ == "__main__":
    unittest.main()
