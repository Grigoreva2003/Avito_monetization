"""Reproduce frozen training, both-look stopping rule and published outputs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxi.hvfhv_data import digest, write_json

p = argparse.ArgumentParser()
p.add_argument("--output", default=".cache/hvfhv-scale-repeat")
a = p.parse_args()
out = Path(a.output)
ref = Path("results/hvfhv_scale")
if out.exists():
    raise SystemExit("Choose a fresh output directory")


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


for n in [1000, 100000, 300000]:
    run(
        "-m",
        "taxi.hvfhv_scale_experiment",
        "prepare",
        "--config",
        f"configs/hvfhv_scale_{n}.json",
        "--prepared",
        f"data/hvfhv_scale/n{n}",
        "--output",
        str(out / f"n{n}"),
    )
run("scripts/evaluate_hvfhv_scale.py", "--output", str(out))
run("scripts/summarize_hvfhv_scale.py", "--output", str(out), "--figures", str(out / "figures"))
dec = json.loads((ref / "stopping_decision.json").read_text())
checks = {}
for n in [1000, 100000, 300000]:
    rf = json.loads((ref / f"n{n}/frozen.json").read_text())
    rep = json.loads((out / f"n{n}/frozen.json").read_text())
    for key in [
        "selected",
        "config",
        "source_sha256",
        "data_sha256",
        "model_sha256",
        "target_sha256",
    ]:
        checks[f"{n}:{key}"] = rf[key] == rep[key]
    for name in rf["model_sha256"]:
        checks[f"{n}:model:{name}"] = digest(ref / f"n{n}/models" / name) == digest(
            out / f"n{n}/models" / name
        )
    if n == 1000 or n in dec["tested_train_sizes"]:
        run(
            "scripts/verify_hvfhv_reproduction.py",
            str(out / f"n{n}"),
            "--reference",
            str(ref / f"n{n}"),
            "--receipt",
            str(out / f"n{n}/reproduction_check.json"),
        )
        checks[f"{n}:all_outputs"] = json.loads(
            (out / f"n{n}/reproduction_check.json").read_text()
        )["passed"]
        if n != 1000:
            checks[f"{n}:corrected_comparison"] = digest(
                ref / f"n{n}/primary_comparison.json"
            ) == digest(out / f"n{n}/primary_comparison.json")
for name in ["primary_comparisons.json", "stopping_decision.json"]:
    checks[name] = digest(ref / name) == digest(out / name)
r = {
    "passed": all(checks.values()),
    "checks": checks,
    "scope": "Same pools and seeds; exact numerical reproduction, not independent evidence",
}
write_json(out / "reproduction_check.json", r)
print(json.dumps(r, indent=2))
sys.exit(0 if r["passed"] else 1)
