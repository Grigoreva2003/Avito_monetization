"""Verify official rows, exact joint quotas, nesting and common random fields."""

import csv
import json
from pathlib import Path
import sys
import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxi.hvfhv_data import write_json, digest
from taxi.hvfhv_model import load_pools, make_fields, arrivals

ROOT = Path(__file__).resolve().parents[1]
sample = ROOT / "data/hvfhv_balanced"
raw = ROOT / ".cache/hvfhv/raw"
out = ROOT / "results/hvfhv_balanced"
c = json.loads((ROOT / "configs/hvfhv_balanced.json").read_text())
cc = json.loads((ROOT / "configs/hvfhv_balanced_control.json").read_text())
q = np.array(
    json.loads((sample / "target_distribution.json").read_text())["origin_destination_hour_counts"]
)
con = duckdb.connect()
checks = {}
months = {}
pools = {}
for month, n in c["month_sample_sizes"].items():
    p = pools[month] = load_pools(sample / f"{month}_pools.npz")
    with (sample / f"{month}_trips.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "data/hvfhv_small" / f"{month}_trips.csv").open() as f:
        old = {int(r["source_row"]) for r in csv.DictReader(f)}
    ids = {int(r["source_row"]) for r in rows}
    hist = np.zeros((8, 3, 3), dtype=int)
    for r in rows:
        hist[
            int(r["hour"]) - 8,
            c["boroughs"].index(r["origin"]),
            c["boroughs"].index(r["destination"]),
        ] += 1
    checks[month + ":size_unique"] = len(rows) == len(ids) == n
    checks[month + ":old_disjoint"] = not bool(ids & old)
    checks[month + ":exact_72_shares"] = bool(
        np.array_equal(hist, q * (n // 1000)) and np.array_equal(hist, p["od_counts"])
    )
    checks[month + ":fixed_arrival_counts"] = bool(np.array_equal(p["counts"], q.sum(axis=2)[None]))
    checks[month + ":3_zones"] = p["lengths"].shape == (1, 8, 3)
    match = con.execute(
        f"""SELECT count(*),count(*) FILTER(WHERE abs(s.driver_pay-r.driver_pay)<1e-10
        AND abs(s.passenger_minutes-r.trip_time/60.0)<1e-10
        AND abs(s.passenger_km-r.trip_miles*1.609344)<1e-10
        AND s.pickup_location=r.PULocationID AND s.dropoff_location=r.DOLocationID
        AND s.source_day=day(r.pickup_datetime) AND s.hour=hour(r.pickup_datetime))
        FROM read_csv_auto('{sample/f'{month}_trips.csv'}') s
        JOIN read_parquet('{raw/f'fhvhv_tripdata_{month}.parquet'}',file_row_number=true) r ON s.source_row=r.file_row_number"""
    ).fetchone()
    checks[month + ":official_attributes"] = match == (n, n)
    months[month] = {"n": n, "matched_attributes": match[1], "old_overlap": len(ids & old)}
control = load_pools(sample / "control/2024-01_pools.npz")
checks["nested_train"] = set(control["row_id"][control["row_id"] >= 0]) < set(
    pools["2024-01"]["row_id"][pools["2024-01"]["row_id"] >= 0]
)
checks["control_quotas"] = bool(np.array_equal(control["od_counts"], q))
# Verify nested rows preserve complete attributes, not just identifiers.
lookup = {
    int(rid): tuple(
        pools["2024-01"][k][idx]
        for k in ["source_day", "destination", "pu", "dz", "pay", "minutes", "km"]
    )
    for idx, rid in np.ndenumerate(pools["2024-01"]["row_id"])
    if rid >= 0
}
checks["control_attributes"] = all(
    lookup[int(rid)]
    == tuple(
        control[k][idx] for k in ["source_day", "destination", "pu", "dz", "pay", "minutes", "km"]
    )
    for idx, rid in np.ndenumerate(control["row_id"])
    if rid >= 0
)
for month, mi, n in [("2024-02", 2, c["validation_episodes"]), ("2024-03", 3, c["test_episodes"])]:
    checks[month + ":common_pool"] = digest(sample / f"{month}_pools.npz") == digest(
        sample / "control" / f"{month}_pools.npz"
    )
    x = make_fields(pools[month], c, mi, n)
    y = make_fields(load_pools(sample / "control" / f"{month}_pools.npz"), cc, mi, n)
    checks[month + ":identical_random_fields"] = all(np.array_equal(x[k], y[k]) for k in x)
checks["same_target_hash"] = digest(sample / "target_distribution.json") == digest(
    sample / "control/target_distribution.json"
)
for s in c["arrival_scenarios"]:
    ref = arrivals(pools["2024-01"]["counts"], q.sum(axis=2).mean(), s, c["arrival_cap"])
    checks[s["name"] + ":same_availability"] = all(
        np.array_equal(ref, arrivals(p["counts"], q.sum(axis=2).mean(), s, c["arrival_cap"]))
        for p in list(pools.values()) + [control]
    )
receipt = {"passed": all(checks.values()), "months": months, "checks": checks}
write_json(out / "data_checks.json", receipt)
print(json.dumps(receipt, indent=2))
sys.exit(0 if receipt["passed"] else 1)
