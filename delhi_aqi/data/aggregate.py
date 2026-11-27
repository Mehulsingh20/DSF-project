"""Combine OpenAQ sensor CSVs into one city-level row per Delhi hour."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from delhi_aqi.paths import HOURLY, RAW_DATA


COLUMNS = ["datetime_utc", "location_id", "sensor_id", "parameter", "units", "value"]
UNIT_SUFFIXES = {
    "µg/m³": "ug_m3", "μg/m³": "ug_m3", "ug/m3": "ug_m3",
    "ppb": "ppb", "ppm": "ppm", "mg/m³": "mg_m3", "mg/m3": "mg_m3",
    "%": "pct", "c": "c", "°c": "c", "deg": "deg", "m/s": "m_s",
}
DIRECTION = ("wind_direction", "deg")


def aggregate(source):
    files = sorted(source.glob("Sensor *.csv"))
    if not files:
        raise ValueError(f"No sensor CSVs in {source}")

    data = pd.concat((pd.read_csv(file, usecols=COLUMNS) for file in files), ignore_index=True)
    data["parameter"] = data["parameter"].str.strip().str.lower()
    units = data["units"].str.strip().str.lower()
    if not units.isin(UNIT_SUFFIXES).all():
        raise ValueError(f"Unsupported units: {units[~units.isin(UNIT_SUFFIXES)].unique().tolist()}")
    data["units"] = units.map(UNIT_SUFFIXES)
    timestamp = pd.to_datetime(data["datetime_utc"], utc=True, errors="coerce", format="ISO8601")
    data["hour_utc"] = timestamp.dt.tz_convert("Asia/Kolkata").dt.floor("h").dt.tz_convert("UTC")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    indexed = data.dropna(subset=["hour_utc", "location_id", "sensor_id", "parameter"])
    if indexed.empty:
        raise ValueError("No timestamped sensor observations found")

    hours = pd.date_range(indexed.hour_utc.min(), indexed.hour_utc.max(), freq="h")
    result = pd.DataFrame(index=hours.rename("hour_utc"))
    for (parameter, unit), group in indexed.groupby(["parameter", "units"]):
        values = group["value"]
        valid = np.isfinite(values)
        if parameter != "temperature":
            valid &= values.ge(0)
        if parameter == "relativehumidity" and unit == "pct":
            valid &= values.le(100)
        if (parameter, unit) == DIRECTION:
            valid &= values.le(360)

        # Give each station one vote, even when several sensors overlap.
        keys = ["hour_utc", "location_id", "sensor_id"]
        readings = group.loc[valid]
        stem = f"{parameter}_{unit}"
        if (parameter, unit) == DIRECTION:
            radians = np.deg2rad(readings["value"])
            vectors = readings.assign(east=np.sin(radians), north=np.cos(radians))
            sensor = vectors.groupby(keys)[["east", "north"]].mean()
            station = sensor.groupby(level=keys[:2]).mean()
            station = station.loc[np.hypot(station.east, station.north) > 1e-12]
            city = station.groupby(level="hour_utc").mean()
            strength = np.hypot(city.east, city.north)
            angle = (np.rad2deg(np.arctan2(city.east, city.north)) % 360) % 360
            result[f"{stem}_circular_mean"] = angle.where(strength > 1e-12)
        else:
            sensor = readings.groupby(keys)["value"].median()
            station = sensor.groupby(level=keys[:2]).median()
            result[f"{stem}_median"] = station.groupby(level="hour_utc").median()

        count = station.groupby(level="hour_utc").size()
        result[f"{stem}_station_count"] = count.reindex(hours, fill_value=0)

    result.insert(0, "hour_ist", result.index.tz_convert("Asia/Kolkata"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW_DATA)
    parser.add_argument("--output", type=Path, default=HOURLY)
    args = parser.parse_args()
    hourly = aggregate(args.source)
    hourly.to_csv(args.output)
    print(f"Wrote {len(hourly):,} hourly rows to {args.output}")
