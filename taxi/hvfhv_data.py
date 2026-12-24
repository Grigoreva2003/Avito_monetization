"""Streaming monthly filtering and stratified sampling of official HVFHV records."""

import argparse
import calendar
import csv
import hashlib
import json
from pathlib import Path
import time
import duckdb
import numpy as np
import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(8 * 1024 * 1024):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare_month(month, c, raw, output):
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"{month}_pools.npz"
    receipt = output / f"{month}_audit.json"
    if dest.exists() and receipt.exists():
        saved = json.loads(receipt.read_text())
        if (
            saved["config_sha256"]
            != hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
        ):
            raise ValueError("Prepared data config differs; choose another output directory")
        if saved["pool_sha256"] != digest(dest):
            raise ValueError("Pool checksum differs")
        print("REUSE", month, flush=True)
        return
    started = time.monotonic()
    file = raw / f"fhvhv_tripdata_{month}.parquet"
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=4")
    (output / "spill").mkdir(exist_ok=True)
    con.execute(f"SET temp_directory='{(output/'spill').resolve()}'")
    cases = " ".join(f"WHEN '{name}' THEN {i}" for i, name in enumerate(c["boroughs"]))
    con.execute(
        f"CREATE VIEW zones AS SELECT LocationID id, CASE Borough {cases} ELSE -1 END z FROM read_csv_auto('{(raw/'taxi_zone_lookup.csv').resolve()}')"
    )
    f = c["filters"]
    last = c["start_hour"] + c["horizon_minutes"] // 60
    licenses = ",".join(repr(x) for x in f["licenses"])
    # Mutually exclusive first-failure categories; predicates are determined before test.
    sql = f"""CREATE TABLE classified AS SELECT file_row_number row_id,
        day(pickup_datetime)::INTEGER AS day_index, hour(pickup_datetime)::INTEGER-{c['start_hour']} AS hour_index,
        p.z::INTEGER origin, d.z::INTEGER destination,
        PULocationID pu, DOLocationID dz, driver_pay::DOUBLE pay,
        trip_time/60.0 AS minutes, trip_miles*1.609344 AS km,
        CASE
        WHEN NOT coalesce(hvfhs_license_num IN ({licenses}),false) THEN '01_license'
        WHEN NOT coalesce(date_trunc('month',pickup_datetime)=DATE '{month}-01'
          AND hour(pickup_datetime)>={c['start_hour']} AND hour(pickup_datetime)<{last},false) THEN '02_month_or_shift'
        WHEN NOT coalesce(p.z>=0 AND d.z>=0,false) THEN '03_geography'
        WHEN NOT coalesce(shared_request_flag='N' AND shared_match_flag='N'
          AND access_a_ride_flag='N' AND wav_request_flag='N',false) THEN '04_special_or_shared'
        WHEN NOT coalesce(isfinite(driver_pay) AND isfinite(trip_miles)
          AND driver_pay BETWEEN {f['min_driver_pay']} AND {f['max_driver_pay']}
          AND trip_miles BETWEEN {f['min_trip_miles']} AND {f['max_trip_miles']}
          AND trip_time BETWEEN {f['min_trip_seconds']} AND {f['max_trip_seconds']},false) THEN '05_numeric_quality'
        WHEN NOT coalesce(abs(epoch(dropoff_datetime-pickup_datetime)-trip_time)<={f['timestamp_tolerance_seconds']},false) THEN '06_time_consistency'
        ELSE 'retained' END status
        FROM read_parquet('{file.resolve()}',file_row_number=true) r
        LEFT JOIN zones p ON r.PULocationID=p.id LEFT JOIN zones d ON r.DOLocationID=d.id"""
    con.execute(sql)
    exclusions = dict(
        con.execute(
            "SELECT status,count(*) FROM classified GROUP BY status ORDER BY status"
        ).fetchall()
    )
    con.execute(
        "CREATE VIEW clean AS SELECT * EXCLUDE(status) FROM classified WHERE status='retained'"
    )
    cols = [
        "n",
        "mean_driver_pay",
        "mean_passenger_minutes",
        "mean_passenger_km",
        "pay_p10",
        "pay_p50",
        "pay_p90",
        "zero_pay_rows",
    ]
    summary = dict(
        zip(
            cols,
            con.execute(
                "SELECT count(*),avg(pay),avg(minutes),avg(km),quantile_cont(pay,.1),quantile_cont(pay,.5),quantile_cont(pay,.9),count(*) FILTER(WHERE pay=0) FROM clean"
            ).fetchone(),
        )
    )
    days = calendar.monthrange(*map(int, month.split("-")))[1]
    hours = c["horizon_minutes"] // 60
    zones = len(c["boroughs"])
    n = c["month_sample_sizes"][month]
    cap = int(np.ceil(n / (hours * zones)))
    quotas = np.full(hours * zones, n // (hours * zones), dtype=int)
    quota_rng = np.random.default_rng(c["sampling_seed"])
    quotas[quota_rng.permutation(hours * zones)[: n % (hours * zones)]] += 1
    quotas = quotas.reshape(hours, zones)
    shape = (1, hours, zones, cap)
    arrays = {
        k: np.full(
            shape,
            -1,
            dtype=(
                np.int64
                if k == "row_id"
                else np.int16 if k in ["destination", "pu", "dz", "source_day"] else np.float64
            ),
        )
        for k in ["row_id", "destination", "pu", "dz", "source_day", "pay", "minutes", "km"]
    }
    counts = np.zeros(shape[:-1], dtype=float)
    lengths = np.zeros_like(counts, dtype=np.int16)
    query = f"""SELECT hour_index,origin,count(*) n,
    arg_min(struct_pack(row_id:=row_id,destination:=destination,pu:=pu,dz:=dz,source_day:=day_index,pay:=pay,minutes:=minutes,km:=km),hash(row_id,{c['sampling_seed']}),{cap}) samples
    FROM clean GROUP BY hour_index,origin ORDER BY hour_index,origin"""
    for h, z, total, samples in con.execute(query).fetchall():
        samples = samples[: quotas[h, z]]
        counts[0, h, z] = total / days
        lengths[0, h, z] = len(samples)
        for k, a in arrays.items():
            a[0, h, z, : len(samples)] = [r[k] for r in samples]
    if int(lengths.sum()) != n:
        raise ValueError("Insufficient trips to fill the stratified sample")
    np.savez_compressed(dest, counts=counts, lengths=lengths, **arrays)
    hourly = con.execute(
        "SELECT hour_index,origin,count(*) n,avg(pay),avg(minutes),avg(km) FROM clean GROUP BY hour_index,origin ORDER BY hour_index,origin"
    ).fetchall()
    with (output / f"{month}_hourly.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["hour_index", "origin", "n", "pay_mean", "minutes_mean", "km_mean"])
        writer.writerows(hourly)
    audit = dict(
        month=month,
        source_file=file.name,
        raw_rows=pq.ParquetFile(file).metadata.num_rows,
        exclusion_first_failure=exclusions,
        summary=summary,
        retained_rows=int(summary["n"]),
        sampled_rows=int(lengths.sum()),
        sample_target=n,
        frequency_counts="full eligible-trip counts divided by calendar days; not offer observations",
        calendar_days=days,
        nonempty_strata=int((lengths > 0).sum()),
        empty_strata=int((lengths == 0).sum()),
        source_sha256=digest(file),
        pool_sha256=digest(dest),
        duckdb=duckdb.__version__,
        config_sha256=hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(),
        seconds=time.monotonic() - started,
    )
    write_json(receipt, audit)
    con.close()
    print(
        json.dumps(
            {
                k: audit[k]
                for k in [
                    "month",
                    "raw_rows",
                    "retained_rows",
                    "sampled_rows",
                    "empty_strata",
                    "seconds",
                ]
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--months", nargs="+", required=True)
    p.add_argument("--config", default="configs/hvfhv_2024.json")
    p.add_argument("--raw", default=".cache/hvfhv/raw")
    p.add_argument("--output", default=".cache/hvfhv/prepared")
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    for month in a.months:
        prepare_month(month, c, Path(a.raw), Path(a.output))


if __name__ == "__main__":
    main()
