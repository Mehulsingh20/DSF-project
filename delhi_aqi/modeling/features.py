"""Hourly inputs shared by the PM2.5 and AQI models."""

import numpy as np
import pandas as pd


PM25 = "pm25_ug_m3_median"
WIND_DIRECTION = "wind_direction_deg_circular_mean"
LAGS = (1, 2, 3, 6, 12, 24, 48, 168)


def forecast_features(data):
    starts = pd.DatetimeIndex(pd.to_datetime(data["hour_utc"], utc=True))
    if starts.hasnans or not (starts[1:] - starts[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected consecutive UTC hours")

    # Forecast once the most recent hourly measurement interval has ended.
    issue = (starts + pd.Timedelta(hours=1)).rename("issue_utc")
    local = issue.tz_convert("Asia/Kolkata")
    measurements = data.filter(regex="(_median|_circular_mean|_station_count|_imputed)$")
    features = measurements.set_axis(issue).astype(float)
    wind = np.deg2rad(features.pop(WIND_DIRECTION))
    features["wind_sin"] = np.sin(wind)
    features["wind_cos"] = np.cos(wind)
    for period, phase in [(24, local.hour), (7, local.day_of_week), (12, local.month - 1)]:
        angle = 2 * np.pi * phase / period
        features[f"calendar_{period}_sin"] = np.sin(angle)
        features[f"calendar_{period}_cos"] = np.cos(angle)

    pm25 = features[PM25]
    for lag in LAGS:
        features[f"pm25_lag_{lag}h"] = pm25.shift(lag)
    for window in (6, 24, 72, 168):
        features[f"pm25_mean_{window}h"] = pm25.rolling(window).mean()
        features[f"pm25_imputed_fraction_{window}h"] = features[f"{PM25}_imputed"].rolling(window).mean()
    return features
