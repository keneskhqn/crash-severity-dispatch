"""Download the STATS19 "last 5 years" CSV files (collision, vehicle, casualty) into data/raw/.

Usage:
    python -m src.data.download

The files hold the five most recent years of final data (2021-2025 when this project was made) under the
names that src/data/make_dataset.py reads; make_dataset keeps only the years in src/config.py.
The Data Guide (Excel file that decodes the numeric codes) is downloaded manually from
https://www.gov.uk/government/statistical-data-sets/road-safety-open-data
and saved to data/raw/.
"""
import sys

import requests

from src.config import DATA_RAW

BASE_URL = "https://data.dft.gov.uk/road-accidents-safety-data"
FILE_NAME = "dft-road-casualty-statistics-{}-last-5-years.csv"
TABLES = ["collision", "vehicle", "casualty"]


def download_table(table: str) -> bool:
    target = DATA_RAW / FILE_NAME.format(table)
    if target.exists():
        print(f"skip   {target.name} (already downloaded)")
        return True
    url = f"{BASE_URL}/{FILE_NAME.format(table)}"
    resp = requests.get(url, stream=True, timeout=60)
    if resp.status_code != 200:
        print(f"FAILED {url}: HTTP {resp.status_code}")
        return False
    partial = target.with_suffix(".part")
    with open(partial, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    partial.replace(target)
    print(f"saved  {target.name} <- {url}")
    return True


def main() -> int:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    ok = [download_table(t) for t in TABLES]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
