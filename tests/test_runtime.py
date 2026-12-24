"""Regression checks for the refactor's safety boundaries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from taxi.provenance import legacy_signature, runtime_signature
from taxi.validation import summarize_validation

ROOT = Path(__file__).resolve().parents[1]


class ProvenanceTests(unittest.TestCase):
    def test_published_signatures_unchanged(self):
        for protocol, path in [
            ("small", "hvfhv_small"),
            ("balanced", "hvfhv_balanced/large"),
            ("scale", "hvfhv_scale/n100000"),
        ]:
            frozen = json.loads((ROOT / "results" / path / "frozen.json").read_text())
            self.assertEqual(legacy_signature(frozen["config"], protocol), frozen["source_sha256"])

    def test_runtime_changes_are_detected(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "engine.py").write_text("VALUE = 1\n")
            first = runtime_signature({"budget": 1}, path)
            (path / "engine.py").write_text("VALUE = 2\n")
            self.assertNotEqual(first, runtime_signature({"budget": 1}, path))
            self.assertNotEqual(first, runtime_signature({"budget": 2}, path))

    def test_validation_summary_requires_no_test(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "validation_episodes.csv").write_text(
                "scenario,menu_size,method,reward,time_violation,distance_violation\nx,1,dp,10,0,0\nx,1,dp,20,0,0\n"
            )
            rows = summarize_validation(path)
            self.assertEqual(rows[0]["reward_mean"], 15)
            self.assertEqual(rows[0]["split"], "validation")
            self.assertFalse((path / "test_episodes.csv").exists())


class ExperimentSmokeTests(unittest.TestCase):
    def test_prepare_and_evaluate_all_methods(self):
        import csv
        from taxi.experiment import prepare, evaluate

        config = json.loads((ROOT / "configs/hvfhv_scale_1000.json").read_text())
        config.update(
            horizon_minutes=60,
            distance_budget_km=20,
            validation_episodes=2,
            test_episodes=2,
            model_menu_samples=4,
            menu_sizes=[1],
            arrival_scenarios=config["arrival_scenarios"][:1],
            threshold_per_minute=[0, 0.5],
            threshold_per_km=[0, 1],
            continuation_scales=[0, 1],
        )
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            prepared = ROOT / "data/hvfhv_scale/n1000"
            prepare(config, prepared, output)
            evaluate(config, prepared, output)
            with (output / "test_episodes.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 12)
            self.assertEqual(len({row["method"] for row in rows}), 6)
            self.assertTrue(all(float(row["time_violation"]) == 0 for row in rows))
