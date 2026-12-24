"""Backward-compatible CLI for the balanced experiment."""

from .cli import experiment_main
from .io import save_csv
from .experiment import records
from .provenance import legacy_signature


def signature(config):
    return legacy_signature(config, "balanced")


if __name__ == "__main__":
    experiment_main(
        "balanced",
        "configs/hvfhv_balanced.json",
        "data/hvfhv_balanced",
        "results/hvfhv_balanced/large",
    )
