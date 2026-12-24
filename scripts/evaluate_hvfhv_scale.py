"""Apply the preregistered two-look stopping rule without retuning."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxi.hvfhv_scale_analysis import assess
from taxi.hvfhv_data import write_json

p = argparse.ArgumentParser()
p.add_argument("--output", default="results/hvfhv_scale")
p.add_argument("--prepared", default="data/hvfhv_scale")
a = p.parse_args()
root = Path(a.output)
if (root / "stopping_decision.json").exists():
    raise SystemExit("Decision already recorded; use fresh output for reproduction")
completed = []
for n in [1000, 100000, 300000]:
    out = root / f"n{n}"
    if (out / "test_complete.json").exists():
        raise SystemExit("Partial existing test; inspect before proceeding")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "taxi.hvfhv_scale_experiment",
            "evaluate",
            "--config",
            f"configs/hvfhv_scale_{n}.json",
            "--prepared",
            str(Path(a.prepared) / f"n{n}"),
            "--output",
            str(out),
        ],
        check=True,
    )
    if n == 1000:
        continue
    result = assess(root, n)
    completed.append(result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if result["supported"]:
        break
write_json(root / "primary_comparisons.json", completed)
write_json(
    root / "stopping_decision.json",
    dict(
        rule="First positive Bonferroni-adjusted 97.5% interval, or stop after 300000",
        tested_train_sizes=[r["train_size"] for r in completed],
        positive_found=any(r["supported"] for r in completed),
        family_alpha=0.05,
        per_comparison_alpha=0.025,
        maximum_tests=2,
        test_fields_fixed=1000,
    ),
)
