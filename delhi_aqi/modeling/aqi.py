"""CPCB-style AQI calculation and concentration predictions."""

import numpy as np
import pandas as pd

from delhi_aqi.modeling.features import forecast_features


HORIZON = 24
MIN_HOURS = 16
POLLUTANTS = {
    "pm25": "pm25_ug_m3_median",
    "pm10": "pm10_ug_m3_median",
    "no2": "no2_ppb_median",
}
# NO2 mixing ratio to mass concentration at 25 °C and 1 atm.
NO2_UG_M3_PER_PPB = 46.0055 / 24.465
BANDS = {
    "pm25": (30, 60, 90, 120, 250),
    "pm10": (50, 100, 250, 350, 430),
    "no2": (40, 80, 180, 280, 400),
}
INDEX_UPPER = np.array([50, 100, 200, 300, 400])
CATEGORIES = ["Good", "Satisfactory", "Moderately polluted", "Poor", "Very poor", "Severe"]


def aqi_from_concentrations(concentrations):
    subindices = {}
    for pollutant, upper_bounds in BANDS.items():
        upper = np.array(upper_bounds)
        lower = np.r_[0, upper[:-1] + 1]
        index_lower = np.r_[0, INDEX_UPPER[:-1] + 1]
        # The Severe concentration band is open-ended. Continue the preceding
        # band's slope from the Severe lower bound and cap the index at 500.
        severe_start = upper[-1] + 1
        severe_end = severe_start + upper[-1] - lower[-1]
        grid = np.r_[np.column_stack([lower, upper]).ravel(), severe_start, severe_end]
        levels = np.r_[np.column_stack([index_lower, INDEX_UPPER]).ravel(), 401, 500]
        rounded = np.floor(concentrations[pollutant].clip(lower=0) + 0.5)
        subindices[pollutant] = np.floor(np.interp(rounded, grid, levels) + 0.5)
    subindices = pd.DataFrame(subindices, index=concentrations.index)
    return subindices.max(axis=1, skipna=False), subindices


def aqi_category(aqi):
    return pd.cut(aqi, bins=[-1, 50, 100, 200, 300, 400, 500], labels=CATEGORIES)


def add_history_features(features):
    """Summarize recent pollution and weather using data available at issue time."""
    columns = (
        "pm25_ug_m3_median", "pm10_ug_m3_median", "no2_ppb_median",
        "wind_speed_m_s_median", "temperature_c_median", "relativehumidity_pct_median",
        "co_ppb_median", "nox_ppb_median",
    )
    history = {}
    for name in columns:
        values = features[name]
        for hours in (3, 12, 24, 48, 72, 168):
            history[f"{name}_mean{hours}"] = values.rolling(hours).mean()
        for hours in (24, 72):
            history[f"{name}_std{hours}"] = values.rolling(hours).std()
        for hours in (6, 24):
            history[f"{name}_delta{hours}"] = values - values.shift(hours)
    return pd.concat([features, pd.DataFrame(history, index=features.index)], axis=1)


def prepare(data, *, extended=True):
    features = forecast_features(data)
    values = data[list(POLLUTANTS.values())].set_axis(features.index)
    values.columns = list(POLLUTANTS)
    values["no2"] *= NO2_UG_M3_PER_PPB
    flags = data[[f"{column}_imputed" for column in POLLUTANTS.values()]]
    flags = flags.set_axis(features.index).set_axis(list(POLLUTANTS), axis=1)

    observed = values.mask(flags)
    # At the issue time, the current source row's measurement interval has ended.
    # The target covers the following 24 intervals, excluding that source row.
    targets = observed.rolling(HORIZON, min_periods=MIN_HOURS).mean().shift(-HORIZON)
    past = values.rolling(HORIZON).mean()
    for pollutant in POLLUTANTS:
        features[f"past_24h_{pollutant}_ug_m3"] = past[pollutant]
        features[f"past_24h_{pollutant}_observed_hours"] = (
            (~flags[pollutant]).rolling(HORIZON).sum()
        )
    return (add_history_features(features) if extended else features), targets, past


def predict_concentrations(model, features):
    if "members" in model:
        ridge, boosting = model["members"]
        return 0.5 * (predict_concentrations(ridge, features) + predict_concentrations(boosting, features))
    features = features.loc[:, model["feature_columns"]]
    predictions = {
        pollutant: pipeline.predict(features).clip(min=0)
        for pollutant, pipeline in model["pipelines"].items()
    }
    return pd.DataFrame(predictions, index=features.index)


def forecast_payload(hourly, bundle):
    """Return the shared API and daily-job forecast from the latest completed hour."""
    hourly = hourly.tail(169)
    features, _, _ = prepare(hourly)
    latest = features.loc[:, bundle["feature_columns"]].tail(1)
    if latest.empty or latest.isna().any().any():
        raise ValueError("At least 169 consecutive source hours are required.")
    concentrations = predict_concentrations(bundle, latest)
    score, subindices = aqi_from_concentrations(concentrations)
    if not np.isfinite(score.iloc[0]):
        raise ValueError("The model did not produce a valid AQI.")
    issue = latest.index[0].tz_convert("Asia/Kolkata")
    end = issue + pd.Timedelta(hours=bundle["horizon_hours"])
    return {
        "location": "Delhi",
        "issue_time": issue.isoformat(),
        "window_end": end.isoformat(),
        "source_hour_start": (issue - pd.Timedelta(hours=1)).isoformat(),
        "horizon_hours": bundle["horizon_hours"],
        "aqi": int(score.iloc[0]),
        "category": str(aqi_category(score).iloc[0]),
        "model": bundle["estimator_name"],
        "pollutants": [
            {
                "name": name,
                "concentration_ug_m3": round(float(concentrations[name].iloc[0]), 2),
                "subindex": int(subindices[name].iloc[0]),
            }
            for name in concentrations
        ],
    }
