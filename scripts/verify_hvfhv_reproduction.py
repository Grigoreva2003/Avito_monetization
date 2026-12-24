"""Check exact outputs and model hashes, ignoring elapsed wall-clock time."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxi.hvfhv_data import digest, write_json

p = argparse.ArgumentParser()
p.add_argument("replica")
p.add_argument("--reference", default="results/hvfhv_small")
p.add_argument("--receipt")
a = p.parse_args()
ref = Path(a.reference)
rep = Path(a.replica)
files = [
    "validation_tuning.csv",
    "validation_episodes.csv",
    "training_values.csv",
    "test_episodes.csv",
    "random_offer_examples.csv",
]
for name in ["summary.csv", "comparisons.csv", "hypotheses.csv", "alternative_gain.csv"]:
    if (rep / name).exists():
        files.append(name)
checks = {name: digest(ref / name) == digest(rep / name) for name in files}
rf = json.loads((ref / "frozen.json").read_text())
rr = json.loads((rep / "frozen.json").read_text())
for key in ["selected", "config", "source_sha256", "data_sha256", "model_sha256"]:
    checks[key] = rf[key] == rr[key]
for name in rf["model_sha256"]:
    checks["model:" + name] = digest(ref / "models" / name) == digest(rep / "models" / name)
receipt = dict(
    passed=all(checks.values()),
    checks=checks,
    scope="same small pools, same random seeds; not independent statistical evidence",
)
if a.receipt:
    write_json(a.receipt, receipt)
print(json.dumps(receipt, indent=2))
sys.exit(0 if receipt["passed"] else 1)
