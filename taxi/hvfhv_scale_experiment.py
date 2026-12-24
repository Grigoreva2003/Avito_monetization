"""Backward-compatible CLI for the scale experiment."""

from .cli import experiment_main
from .io import save_csv
from .experiment import records
from .provenance import legacy_signature


def signature(config):
    return legacy_signature(config, "scale")


if __name__ == "__main__":
    experiment_main(
        "scale",
        "configs/hvfhv_scale_100000.json",
        "data/hvfhv_scale/n100000",
        "results/hvfhv_scale/n100000",
    )
