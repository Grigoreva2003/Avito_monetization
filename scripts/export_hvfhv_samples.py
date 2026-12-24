"""Readable copies of the exact small trip pools, with original-file row provenance."""

import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxi.hvfhv_model import load_pools

root = Path(__file__).resolve().parents[1]
c = json.loads((root / "configs/hvfhv_2024.json").read_text())
for month in c["month_sample_sizes"]:
    p = load_pools(root / "data/hvfhv_small" / f"{month}_pools.npz")
    rows = []
    for h in range(8):
        for z in range(5):
            for i in range(int(p["lengths"][0, h, z])):
                rows.append(
                    dict(
                        month=month,
                        source_day=int(p["source_day"][0, h, z, i]),
                        hour=h + c["start_hour"],
                        origin=c["boroughs"][z],
                        destination=c["boroughs"][int(p["destination"][0, h, z, i])],
                        source_row=int(p["row_id"][0, h, z, i]),
                        pickup_location=int(p["pu"][0, h, z, i]),
                        dropoff_location=int(p["dz"][0, h, z, i]),
                        driver_pay=float(p["pay"][0, h, z, i]),
                        passenger_minutes=float(p["minutes"][0, h, z, i]),
                        passenger_km=float(p["km"][0, h, z, i]),
                    )
                )
    with (root / "data/hvfhv_small" / f"{month}_trips.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert len(rows) == c["month_sample_sizes"][month]
print("Exported exact 1000/200/300 trip samples.")
