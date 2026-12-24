"""CLI for scale fixed-geography sampling."""

from .sampling import integer_quotas, build_pool, export_rows
from .cli import sampling_main

if __name__ == "__main__":
    sampling_main(
        "configs/hvfhv_scale_100000.json", "data/hvfhv_scale/n100000", exclude_balanced_test=True
    )
