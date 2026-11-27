"""Download hourly CPCB sensor data from OpenAQ."""

import argparse
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from delhi_aqi.paths import RAW_DATA


BASE_URL = "https://api.openaq.org/v3"
CENTER = "28.6139,77.2090"
RADIUS_METRES = 10_000
PAGE_SIZE = 1000


def get(session, endpoint, params):
    for attempt in range(6):
        try:
            response = session.get(f"{BASE_URL}/{endpoint}", params=params, timeout=60)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 429:
            time.sleep(int(response.headers.get("x-ratelimit-reset", 60)) + 1)
            continue
        if response.status_code == 408 or response.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        response.raise_for_status()
        if int(response.headers.get("x-ratelimit-remaining", 10)) < 2:
            time.sleep(int(response.headers.get("x-ratelimit-reset", 60)) + 1)
        return response.json()["results"]
    raise RuntimeError(f"OpenAQ request failed after retries for {endpoint}")


def discover_sensors(session, start):
    providers = get(session, "providers", {"limit": PAGE_SIZE})
    cpcb = [
        provider for provider in providers
        if "cpcb" in provider["name"].lower()
        or "cpcb" in str(provider.get("sourceName", "")).lower()
    ]
    if not cpcb:
        raise RuntimeError("No CPCB provider found on OpenAQ.")
    locations = get(session, "locations", {
        "coordinates": CENTER,
        "radius": RADIUS_METRES,
        "providers_id": ",".join(str(provider["id"]) for provider in cpcb),
        "limit": PAGE_SIZE,
    })
    sensors = []
    for location in locations:
        last = (location.get("datetimeLast") or {}).get("utc")
        if last and last < start:
            continue
        for sensor in location["sensors"]:
            sensors.append({
                "parameter": sensor["parameter"]["name"],
                "units": sensor["parameter"]["units"],
                "sensor_id": sensor["id"],
                "location_id": location["id"],
                "station": location["name"],
            })
    return sensors


def fetch_sensor(session, sensor_id, start, end):
    page = 1
    while True:
        batch = get(session, f"sensors/{sensor_id}/hours", {
            "datetime_from": start, "datetime_to": end, "limit": PAGE_SIZE, "page": page,
        })
        yield from batch
        if len(batch) < PAGE_SIZE:
            return
        page += 1


def sensor_frame(observations, sensor):
    frame = pd.DataFrame([{
        "datetime_utc": row["period"]["datetimeFrom"]["utc"],
        "datetime_local": row["period"]["datetimeFrom"]["local"],
        "value": row["value"],
        **sensor,
    } for row in observations])
    return frame.drop_duplicates("datetime_utc").sort_values("datetime_utc")


def download(session, output, years):
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=365 * years)
    window = [timepoint.strftime("%Y-%m-%dT%H:%M:%SZ") for timepoint in (start, end)]
    sensors = discover_sensors(session, window[0])
    output.mkdir(parents=True, exist_ok=True)
    index_columns = ["location_id", "station", "sensor_id", "parameter", "units"]
    pd.DataFrame(sensors, columns=index_columns).to_csv(output / "_sensor_index.csv", index=False)

    for position, sensor in enumerate(sensors, 1):
        label = re.sub(r'[\\/:*?"<>|]+', "_", f"{sensor['station']} {sensor['parameter']}").strip()
        path = output / f"Sensor {sensor['sensor_id']} ({label}).csv"
        prefix = f"[{position}/{len(sensors)}] {path.name}"
        if path.exists():
            print(f"{prefix} · already saved")
            continue
        try:
            observations = list(fetch_sensor(session, sensor["sensor_id"], *window))
        except (requests.RequestException, RuntimeError) as error:
            print(f"{prefix} · failed ({error})")
            continue
        if not observations:
            print(f"{prefix} · no data")
            continue
        frame = sensor_frame(observations, sensor)
        frame.to_csv(path, index=False)
        print(f"{prefix} · saved {len(frame):,} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RAW_DATA)
    parser.add_argument("--years", type=float, default=3)
    args = parser.parse_args()
    if args.years <= 0:
        parser.error("--years must be positive")
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        parser.error("Set OPENAQ_API_KEY before requesting OpenAQ data.")
    with requests.Session() as session:
        session.headers["X-API-Key"] = key
        download(session, args.output, args.years)


if __name__ == "__main__":
    main()
