"""Download the three official HVFHV monthly Parquet files without loading them into RAM."""

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

URLS = {
    f"fhvhv_tripdata_2024-{m:02}.parquet": f"https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-{m:02}.parquet"
    for m in (1, 2, 3)
}
URLS["taxi_zone_lookup.csv"] = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"


def download(item, root):
    name, url = item
    dest = root / name
    tmp = root / (name + ".part")
    start = time.time()
    if not dest.exists():
        request = urllib.request.Request(
            url, headers={"User-Agent": "DRC2-coursework-reproducible-research/1.0"}
        )
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as stream:
            while chunk := response.read(4 * 1024 * 1024):
                stream.write(chunk)
        tmp.replace(dest)
    h = hashlib.sha256()
    with dest.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            h.update(chunk)
    print(f"{name}: {dest.stat().st_size/1e6:.1f} MB; {time.time()-start:.1f}s", flush=True)
    return dict(name=name, url=url, bytes=dest.stat().st_size, sha256=h.hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=".cache/hvfhv/raw")
    a = p.parse_args()
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda item: download(item, root), URLS.items()))
    (root / "download_manifest.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
