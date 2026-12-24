"""Backward-compatible CLI for the small experiment."""

from .cli import experiment_main
from .io import save_csv
from .experiment import records
from .provenance import legacy_signature


def signature(config):
    return legacy_signature(config, "small")


if __name__ == "__main__":
    experiment_main("small", "configs/hvfhv_2024.json", "data/hvfhv_small", "results/hvfhv_small")
