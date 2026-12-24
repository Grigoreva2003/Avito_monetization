"""CLI for balanced fixed-geography sampling."""

from .sampling import integer_quotas, build_pool, export_rows
from .cli import sampling_main

if __name__ == "__main__":
    sampling_main("configs/hvfhv_balanced.json", "data/hvfhv_balanced", exclude_balanced_test=False)
