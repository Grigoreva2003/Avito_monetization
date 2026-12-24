"""Verify every published trip tuple against its row in the official Parquet file."""

import argparse
import json
from pathlib import Path
import sys
import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taxi.hvfhv_data import write_json

p = argparse.ArgumentParser()
p.add_argument("--raw", default=".cache/hvfhv/raw")
p.add_argument("--sample", default="data/hvfhv_small")
p.add_argument("--receipt", default="results/hvfhv_small/provenance_check.json")
a = p.parse_args()
raw = Path(a.raw).resolve()
sample = Path(a.sample).resolve()
con = duckdb.connect()
checks = {}
for month, n in [("2024-01", 1000), ("2024-02", 200), ("2024-03", 300)]:
    row = con.execute(
        f"""SELECT count(*),count(*) FILTER(WHERE abs(s.driver_pay-r.driver_pay)<1e-10
        AND abs(s.passenger_minutes-r.trip_time/60.0)<1e-10
        AND abs(s.passenger_km-r.trip_miles*1.609344)<1e-10
        AND s.pickup_location=r.PULocationID AND s.dropoff_location=r.DOLocationID
        AND s.source_day=day(r.pickup_datetime) AND s.hour=hour(r.pickup_datetime))
        FROM read_csv_auto('{sample/f'{month}_trips.csv'}') s
        JOIN read_parquet('{raw/f'fhvhv_tripdata_{month}.parquet'}',file_row_number=true) r ON s.source_row=r.file_row_number"""
    ).fetchone()
    checks[month] = {
        "expected": n,
        "matched_row_ids": row[0],
        "matched_attributes": row[1],
        "passed": row == (n, n),
    }
result = {"passed": all(v["passed"] for v in checks.values()), "months": checks}
write_json(a.receipt, result)
print(json.dumps(result, indent=2))
sys.exit(0 if result["passed"] else 1)
