"""Three-zone samples with exactly fixed January hour-origin-destination quotas."""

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


from .io import digest, write_json


def prepare_month(month, c, raw, output, exclude_balanced_test=False):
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
    cases = " ".join(f"WHEN '{name}' THEN {i}" for name, i in c["zone_map"].items())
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
    previous = Path(__file__).resolve().parents[1] / "data/hvfhv_small" / f"{month}_trips.csv"
    extra = ""
    if month == "2024-03" and exclude_balanced_test:
        earlier = Path(__file__).resolve().parents[1] / "data/hvfhv_balanced" / f"{month}_trips.csv"
        extra = f" AND row_id NOT IN (SELECT source_row FROM read_csv_auto('{earlier}'))"
    con.execute(
        f"CREATE VIEW clean AS SELECT * EXCLUDE(status) FROM classified WHERE status='retained' AND row_id NOT IN (SELECT source_row FROM read_csv_auto('{previous}')){extra}"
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
    hist = np.zeros((hours, zones, zones), dtype=np.int64)
    for h, z, d, n in con.execute(
        "SELECT hour_index,origin,destination,count(*) FROM clean GROUP BY hour_index,origin,destination"
    ).fetchall():
        hist[h, z, d] = n
    target_path = output / "target_distribution.json"
    if month == "2024-01":
        q = integer_quotas(hist, c["target_base_size"])
        target = dict(
            quantization_base=c["target_base_size"],
            origin_destination_hour_counts=q.tolist(),
            january_eligible_counts=hist.tolist(),
            source_month=month,
            source_sha256=digest(file),
            zone_map=c["zone_map"],
            max_cell_share_error=float(np.max(np.abs(q / q.sum() - hist / hist.sum()))),
        )
        write_json(target_path, target)
    else:
        target = json.loads(target_path.read_text())
        q = np.asarray(target["origin_destination_hour_counts"])
    n = c["month_sample_sizes"][month]
    if n % c["target_base_size"]:
        raise ValueError("Sample size must be a multiple of fixed quota base")
    quotas = q * (n // c["target_base_size"])
    if np.any(quotas > hist):
        raise ValueError(
            "Not enough trips for fixed quotas; no test-dependent reallocation allowed"
        )
    cap = int(quotas.max())
    groups = {}
    control_groups = {}
    query = f"""SELECT hour_index,origin,destination,
    arg_min(struct_pack(row_id:=row_id,destination:=destination,pu:=pu,dz:=dz,source_day:=day_index,pay:=pay,minutes:=minutes,km:=km),hash(row_id,{c['sampling_seed']}),{cap}) samples
    FROM clean GROUP BY hour_index,origin,destination ORDER BY hour_index,origin,destination"""
    for h, z, d, samples in con.execute(query).fetchall():
        groups.setdefault((h, z), []).extend(samples[: quotas[h, z, d]])
        if month == "2024-01":
            control_groups.setdefault((h, z), []).extend(samples[: q[h, z, d]])
    build_pool(dest, groups, q, quotas, hours, zones)
    export_rows(output / f"{month}_trips.csv", groups, c, month)
    if month == "2024-01":
        control = output / "control"
        control.mkdir(exist_ok=True)
        build_pool(control / f"{month}_pools.npz", control_groups, q, q, hours, zones)
        export_rows(control / f"{month}_trips.csv", control_groups, c, month)
    audit = dict(
        month=month,
        source_file=file.name,
        raw_rows=pq.ParquetFile(file).metadata.num_rows,
        exclusion_first_failure=exclusions,
        summary=summary,
        retained_rows=int(summary["n"]),
        sampled_rows=n,
        prior_rows_excluded=exclusions.get("retained", 0) - summary["n"],
        sample_target=n,
        frequency_counts="same quantized January OD-hour distribution for every month and cohort",
        calendar_days=days,
        target_sha256=digest(target_path),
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
                    "prior_rows_excluded",
                    "seconds",
                ]
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def integer_quotas(counts, n):
    counts = np.asarray(counts)
    active = counts > 0
    if n < int(active.sum()):
        raise ValueError("Quota base too small")
    target = n * counts / counts.sum()
    q = active.astype(int)
    for _ in range(n - int(q.sum())):
        i = np.argmax(np.where(active, target - q, -np.inf))
        q.flat[i] += 1
    return q


def build_pool(path, groups, q, quotas, hours, zones):
    cap = max(len(rows) for rows in groups.values())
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
    lengths = np.zeros(shape[:-1], dtype=np.int16)
    for (h, z), rows in groups.items():
        lengths[0, h, z] = len(rows)
        for k, a in arrays.items():
            a[0, h, z, : len(rows)] = [r[k] for r in rows]
    assert int(lengths.sum()) == int(quotas.sum())
    np.savez_compressed(
        path, counts=q.sum(axis=2)[None].astype(float), lengths=lengths, od_counts=quotas, **arrays
    )


def export_rows(path, groups, c, month):
    rows = []
    for (h, z), items in sorted(groups.items()):
        for r in items:
            rows.append(
                dict(
                    month=month,
                    hour=h + c["start_hour"],
                    origin=c["boroughs"][z],
                    destination=c["boroughs"][r["destination"]],
                    source_row=r["row_id"],
                    source_day=r["source_day"],
                    pickup_location=r["pu"],
                    dropoff_location=r["dz"],
                    driver_pay=r["pay"],
                    passenger_minutes=r["minutes"],
                    passenger_km=r["km"],
                )
            )
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
