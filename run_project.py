"""One-command reproduction of the published real-taxi experiment."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*arguments: str) -> None:
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".cache/reproduction", help="Fresh output directory.")
    parser.add_argument(
        "--prepare-only", action="store_true", help="February comparison without test access."
    )
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("Output directory already exists; choose a fresh path.")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    run("-m", "unittest", "discover", "-s", "tests", "-q")
    if args.prepare_only:
        from taxi.validation import summarize_validation

        for size in [1000, 100000, 300000]:
            cohort = output / f"n{size}"
            run(
                "-m",
                "taxi.hvfhv_scale_experiment",
                "prepare",
                "--config",
                f"configs/hvfhv_scale_{size}.json",
                "--prepared",
                f"data/hvfhv_scale/n{size}",
                "--output",
                cohort,
            )
            summarize_validation(cohort)
        print(f"Validation only: {output}")
    else:
        run("scripts/reproduce_hvfhv_scale.py", "--output", output)
        print(f'Exact reproduction: {output / "reproduction_check.json"}')


if __name__ == "__main__":
    main()
