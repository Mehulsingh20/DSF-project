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


def prepare(data):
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
    return features, targets, past


def predict_concentrations(model, features):
    predictions = {
        pollutant: pipeline.predict(features).clip(min=0)
        for pollutant, pipeline in model["pipelines"].items()
    }
    return pd.DataFrame(predictions, index=features.index)
