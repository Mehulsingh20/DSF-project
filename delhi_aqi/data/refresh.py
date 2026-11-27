"""Catch the Delhi sensor history up and publish a rolling 24-hour forecast."""

import argparse
import fcntl
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

from delhi_aqi.data.aggregate import aggregate
from delhi_aqi.data.clean import mask_sparse_measurements
from delhi_aqi.data.extract import fetch_sensor, sensor_frame
from delhi_aqi.data.fill import fill_measurements
from delhi_aqi.modeling.aqi import POLLUTANTS, forecast_payload
from delhi_aqi.paths import (
    AQI_MODEL, CLEAN_HOURLY, CONTINUOUS_HOURLY, HOURLY, RAW_DATA,
)


logger = logging.getLogger("uvicorn.error")
TZ = "Asia/Kolkata"
MINIMUM_STATIONS = 5
OVERLAP = pd.Timedelta(days=2)
SENSOR_METADATA = ["sensor_id", "location_id", "station", "parameter", "units"]


def atomic_csv(frame, path, *, index=False):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output:
        staged = Path(output.name)
        try:
            frame.to_csv(output, index=index)
            output.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def update_sensors(session, raw_dir, start, cutoff):
    failures = 0
    updated = 0
    for path in sorted(raw_dir.glob("Sensor *.csv")):
        history = pd.read_csv(path)
        if history.empty:
            continue
        sensor = history.iloc[-1][SENSOR_METADATA].to_dict()
        try:
            observations = list(fetch_sensor(
                session, sensor["sensor_id"], start.isoformat(), cutoff.isoformat(),
            ))
        except (requests.RequestException, RuntimeError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status in (401, 403):
                raise RuntimeError(f"OpenAQ rejected authentication or access (HTTP {status}).") from error
            failures += 1
            logger.warning("OpenAQ sensor %s failed: %s", sensor["sensor_id"], error)
            continue
        if not observations:
            continue
        incoming = sensor_frame(observations, sensor)
        timestamps = pd.to_datetime(incoming["datetime_utc"], utc=True, format="ISO8601")
        # OpenAQ may include the interval starting at datetime_to.
        incoming = incoming.loc[(timestamps >= start) & (timestamps < cutoff)]
        if incoming.empty:
            continue
        combined = pd.concat([history, incoming], ignore_index=True)
        combined["_timestamp"] = pd.to_datetime(combined["datetime_utc"], utc=True, format="ISO8601")
        combined = combined.drop_duplicates("_timestamp", keep="last").sort_values("_timestamp")
        atomic_csv(combined.drop(columns="_timestamp"), path)
        updated += 1
    logger.info("Received OpenAQ readings for %s sensors; %s requests failed.", updated, failures)


def refresh(session, cutoff, raw_dir, hourly_path, clean_path, continuous_path, model_path):
    previous = pd.read_csv(continuous_path, usecols=["hour_utc"])
    last_published_hour = pd.to_datetime(previous["hour_utc"].iloc[-1], utc=True)
    start = last_published_hour - OVERLAP
    if start >= cutoff:
        return None
    update_sensors(session, raw_dir, start, cutoff)
    hourly = aggregate(raw_dir)
    hourly = hourly.loc[hourly.index < cutoff]
    clean = mask_sparse_measurements(hourly, MINIMUM_STATIONS)
    eligible = clean[list(POLLUTANTS.values())].notna().all(axis=1)
    if not eligible.any() or clean.index[eligible][-1] <= last_published_hour:
        logger.info("OpenAQ has no newer hour with sufficient coverage for all AQI pollutants.")
        return None
    latest = clean.index[eligible][-1]
    hourly = hourly.loc[:latest]
    clean = clean.loc[:latest]
    continuous = fill_measurements(clean.reset_index())
    bundle = joblib.load(model_path)
    with threadpool_limits(limits=2):
        prediction = forecast_payload(continuous, bundle)
    atomic_csv(hourly, hourly_path, index=True)
    atomic_csv(clean, clean_path, index=True)
    # FastAPI watches this file. Replace it only after preprocessing and inference pass.
    atomic_csv(continuous, continuous_path)
    return prediction


def refresh_from_environment(raw_dir=None, artifact_dir=None):
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        raise ValueError("Set OPENAQ_API_KEY before requesting OpenAQ data.")
    raw_dir = Path(raw_dir or os.environ.get("AQI_RAW_DIR") or RAW_DATA)
    directory = artifact_dir or os.environ.get("AQI_DATA_DIR")
    paths = (HOURLY, CLEAN_HOURLY, CONTINUOUS_HOURLY, AQI_MODEL)
    if directory:
        paths = tuple(Path(directory) / path.name for path in paths)

    with (raw_dir / ".sensor-refresh.lock").open("a") as lock, requests.Session() as session:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("An OpenAQ refresh is already running.")
            return None
        session.headers["X-API-Key"] = key
        cutoff = pd.Timestamp.now(tz=TZ).floor("h").tz_convert("UTC")
        return refresh(session, cutoff, raw_dir, *paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        forecast = refresh_from_environment(args.raw_dir, args.artifact_dir)
        if forecast is not None:
            print(json.dumps(forecast, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"OpenAQ refresh failed: {error}\n")


if __name__ == "__main__":
    main()
