"""Validate nested train sets, fixed geography, held-out rows and source tuples."""

import csv
import json
import sys
from pathlib import Path
import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxi.hvfhv_data import digest, write_json
from taxi.hvfhv_model import load_pools, make_fields

R = Path(__file__).resolve().parents[1]
data = R / "data/hvfhv_scale"
raw = R / ".cache/hvfhv/raw"
out = R / "results/hvfhv_scale"
q = np.array(
    json.loads((data / "n1000/target_distribution.json").read_text())[
        "origin_destination_hour_counts"
    ]
)
checks = {}
ids = {}
for n in [1000, 100000, 300000]:
    p = load_pools(data / f"n{n}/2024-01_pools.npz")
    ids[n] = set(p["row_id"][p["row_id"] >= 0].tolist())
    checks[f"{n}:size"] = len(ids[n]) == n
    checks[f"{n}:fixed_72_quotas"] = bool(np.array_equal(p["od_counts"], q * (n // 1000)))
    checks[f"{n}:same_availability"] = bool(np.array_equal(p["counts"], q.sum(axis=2)[None]))
    checks[f"{n}:3_zones"] = p["counts"].shape == (1, 8, 3)
    checks[f"{n}:same_target"] = digest(data / f"n{n}/target_distribution.json") == digest(
        R / "data/hvfhv_balanced/target_distribution.json"
    )
    for month in ["2024-02", "2024-03"]:
        checks[f"{n}:{month}:same_pool"] = digest(data / f"n{n}/{month}_pools.npz") == digest(
            data / f"n100000/{month}_pools.npz"
        )
        checks[f"{n}:{month}:same_csv"] = digest(data / f"n{n}/{month}_trips.csv") == digest(
            data / f"n100000/{month}_trips.csv"
        )
checks["train_nested"] = ids[1000] < ids[100000] < ids[300000]
small = load_pools(R / "data/hvfhv_balanced/2024-01_pools.npz")
checks["prior_10000_nested"] = (
    ids[1000] < set(small["row_id"][small["row_id"] >= 0].tolist()) < ids[100000]
)
checks["control_unchanged"] = digest(data / "n1000/2024-01_pools.npz") == digest(
    R / "data/hvfhv_balanced/control/2024-01_pools.npz"
)
checks["validation_unchanged"] = digest(data / "n1000/2024-02_pools.npz") == digest(
    R / "data/hvfhv_balanced/2024-02_pools.npz"
)
con = duckdb.connect()
months = {}
for month, n, co in [
    ("2024-01", 300000, "n300000"),
    ("2024-02", 2000, "n100000"),
    ("2024-03", 30000, "n100000"),
]:
    path = data / co / f"{month}_trips.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    c = json.loads((R / "configs/hvfhv_scale_100000.json").read_text())
    hist = np.zeros((8, 3, 3), int)
    used = set()
    for r in rows:
        used.add(int(r["source_row"]))
        hist[
            int(r["hour"]) - 8,
            c["boroughs"].index(r["origin"]),
            c["boroughs"].index(r["destination"]),
        ] += 1
    checks[month + ":unique"] = len(used) == len(rows) == n
    checks[month + ":exact_csv_quotas"] = bool(np.array_equal(hist, q * (n // 1000)))
    if month == "2024-03":
        previous = set()
        for folder in ["hvfhv_small", "hvfhv_balanced"]:
            with (R / "data" / folder / f"{month}_trips.csv").open() as f:
                previous.update(int(r["source_row"]) for r in csv.DictReader(f))
        checks["fresh_march_disjoint"] = not bool(used & previous)
    match = con.execute(
        f"""SELECT count(*),count(*) FILTER(WHERE abs(s.driver_pay-r.driver_pay)<1e-10
        AND abs(s.passenger_minutes-r.trip_time/60.0)<1e-10 AND abs(s.passenger_km-r.trip_miles*1.609344)<1e-10
        AND s.pickup_location=r.PULocationID AND s.dropoff_location=r.DOLocationID
        AND s.source_day=day(r.pickup_datetime) AND s.hour=hour(r.pickup_datetime))
        FROM read_csv_auto('{path}') s JOIN read_parquet('{raw/f'fhvhv_tripdata_{month}.parquet'}',file_row_number=true) r ON s.source_row=r.file_row_number"""
    ).fetchone()
    checks[month + ":official_attributes"] = match == (n, n)
    months[month] = {"n": n, "matched_attributes": match[1]}
# Complete configurations differ only in declared train sizes/version labels.
cs = [json.loads((R / f"configs/hvfhv_scale_{n}.json").read_text()) for n in [1000, 100000, 300000]]
for c in cs:
    c.pop("cohort")
    c["month_sample_sizes"].pop("2024-01")
checks["same_field_and_algorithm_config"] = cs[0] == cs[1] == cs[2]
# Directly compare generated fields for all 1000 test seeds; release before next cohort.
c0 = json.loads((R / "configs/hvfhv_scale_1000.json").read_text())
pool = load_pools(data / "n1000/2024-03_pools.npz")
f0 = make_fields(pool, c0, 3, 1000)
for n in [100000, 300000]:
    cn = json.loads((R / f"configs/hvfhv_scale_{n}.json").read_text())
    fn = make_fields(pool, cn, 3, 1000)
    checks[f"{n}:identical_1000_fields"] = all(np.array_equal(f0[k], fn[k]) for k in f0)
    del fn
del f0
r = {
    "passed": all(checks.values()),
    "unique_source_rows_verified": 332000,
    "months": months,
    "checks": checks,
}
write_json(out / "data_checks.json", r)
print(json.dumps(r, indent=2))
sys.exit(0 if r["passed"] else 1)
