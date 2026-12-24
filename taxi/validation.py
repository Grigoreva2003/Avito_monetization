"""Summarize February only; this entry point never reads test files."""

import csv
from pathlib import Path
import numpy as np
from .io import save_csv


def summarize_validation(output: Path) -> list[dict]:
    with (output / "validation_episodes.csv").open() as stream:
        records = list(csv.DictReader(stream))
    groups = {}
    for record in records:
        key = (record["scenario"], record["menu_size"], record["method"])
        groups.setdefault(key, []).append(record)
    summary = []
    for (scenario, menu_size, method), rows in sorted(groups.items()):
        reward = np.array([float(row["reward"]) for row in rows])
        summary.append(
            dict(
                split="validation",
                scenario=scenario,
                menu_size=int(menu_size),
                method=method,
                n=len(rows),
                reward_mean=float(reward.mean()),
                reward_sd=float(reward.std(ddof=1)),
                time_violation_max=max(float(row["time_violation"]) for row in rows),
                distance_violation_max=max(float(row["distance_violation"]) for row in rows),
            )
        )
    save_csv(output / "validation_summary.csv", summary)
    return summary
