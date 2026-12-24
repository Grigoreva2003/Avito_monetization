"""Thin command-line adapters; experimental logic lives in experiment.py."""

import argparse
import json
from pathlib import Path
from .experiment import prepare, evaluate
from .sampling import prepare_month


def experiment_main(protocol: str, config: str, prepared: str, output: str) -> None:
    parser = argparse.ArgumentParser(
        description="Train/validate or evaluate a frozen HVFHV policy."
    )
    parser.add_argument("stage", choices=["prepare", "evaluate"])
    parser.add_argument("--config", default=config)
    parser.add_argument("--prepared", default=prepared)
    parser.add_argument("--output", default=output)
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text())
    action = prepare if args.stage == "prepare" else evaluate
    action(settings, Path(args.prepared), Path(args.output), protocol=protocol)


def sampling_main(config: str, output: str, exclude_balanced_test: bool) -> None:
    parser = argparse.ArgumentParser(
        description="Sample complete trips under fixed OD-hour quotas."
    )
    parser.add_argument("--months", nargs="+", required=True)
    parser.add_argument("--config", default=config)
    parser.add_argument("--raw", default=".cache/hvfhv/raw")
    parser.add_argument("--output", default=output)
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text())
    for month in args.months:
        prepare_month(month, settings, Path(args.raw), Path(args.output), exclude_balanced_test)
