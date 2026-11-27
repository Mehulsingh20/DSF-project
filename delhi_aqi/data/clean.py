"""Mask hourly measurements with insufficient station coverage."""

import argparse
from pathlib import Path

import pandas as pd

from delhi_aqi.paths import CLEAN_HOURLY, HOURLY


def mask_sparse_measurements(hourly, minimum_stations):
    cleaned = hourly.copy()
    for column in hourly:
        if column.endswith(("_median", "_circular_mean")):
            stem = column.removesuffix("_median").removesuffix("_circular_mean")
            cleaned[column] = hourly[column].where(
                hourly[f"{stem}_station_count"].ge(minimum_stations)
            )
    return cleaned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HOURLY)
    parser.add_argument("--output", type=Path, default=CLEAN_HOURLY)
    parser.add_argument("--minimum-stations", type=int, default=5)
    args = parser.parse_args()
    if args.minimum_stations < 1:
        parser.error("--minimum-stations must be positive")
    source = pd.read_csv(args.source)
    cleaned = mask_sparse_measurements(source, args.minimum_stations)
    cleaned.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
