"""Download yearly STATS19 CSV files (collision, vehicle, casualty) into data/raw/.

Usage:
    python -m src.data.download
    python -m src.data.download --years 2023 2024

The Data Guide (Excel file that decodes the numeric codes) is downloaded manually from
https://www.gov.uk/government/statistical-data-sets/road-safety-open-data
and saved to data/raw/.
"""
import argparse
import sys

import requests

from src.config import ALL_YEARS, DATA_RAW

BASE_URL = "https://data.dft.gov.uk/road-accidents-safety-data"
TABLES = {
    "collision": ["collision", "accident"],
    "vehicle": ["vehicle"],
    "casualty": ["casualty"],
}


def download_table(table: str, year: int) -> bool:
    target = DATA_RAW / f"{table}-{year}.csv"
    if target.exists():
        print(f"skip   {target.name} (already downloaded)")
        return True
    for name in TABLES[table]:
        url = f"{BASE_URL}/dft-road-casualty-statistics-{name}-{year}.csv"
        resp = requests.get(url, stream=True, timeout=60)
        if resp.status_code == 200:
            with open(target, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
            print(f"saved  {target.name} <- {url}")
            return True
    print(f"FAILED {table} {year}: no file found (check the year on the gov.uk page)")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=ALL_YEARS)
    args = parser.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    ok = all(download_table(t, y) for y in args.years for t in TABLES)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
