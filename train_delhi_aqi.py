"""Forecast the CPCB-style AQI of the next 24 hours from Delhi's hourly aggregates."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from train_delhi_pm25 import forecast_features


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


def fit_model(features, targets, training, estimator):
    return {
        "pipelines": {
            pollutant: make_pipeline(StandardScaler(), estimator()).fit(
                features.loc[training], targets.loc[training, pollutant]
            )
            for pollutant in POLLUTANTS
        },
        "feature_columns": features.columns.tolist(),
        "horizon_hours": HORIZON,
    }


def train(data, model_path, predictions_path):
    features, targets, past = prepare(data)
    issue = features.index
    target_end = issue + pd.Timedelta(hours=HORIZON)
    val_start = issue[int(len(issue) * 0.70)]
    test_start = issue[int(len(issue) * 0.85)]
    usable = features.notna().all(axis=1) & targets.notna().all(axis=1)
    training = usable & (target_end < val_start)
    validation = usable & (issue >= val_start) & (target_end < test_start)
    test = usable & (issue >= test_start)
    if not (training.any() and validation.any() and test.any()):
        raise ValueError("Training, validation, and test need eligible 24-hour AQI windows")

    actual_aqi, _ = aqi_from_concentrations(targets)
    baseline_aqi, _ = aqi_from_concentrations(past)
    candidates = {
        "Ridge": lambda: Ridge(alpha=10),
        "Gradient boosting": lambda: HistGradientBoostingRegressor(
            max_iter=250, max_leaf_nodes=15, min_samples_leaf=30,
            learning_rate=0.04, early_stopping=False, random_state=42,
        ),
    }
    validation_scores = {}
    models = {}
    with threadpool_limits(limits=2):
        for name, estimator in candidates.items():
            model = fit_model(features, targets, training, estimator)
            predicted = predict_concentrations(model, features.loc[validation])
            score, _ = aqi_from_concentrations(predicted)
            validation_scores[name] = mean_absolute_error(actual_aqi.loc[validation], score)
            models[name] = model
            print(f"Validation {name} AQI MAE: {validation_scores[name]:.2f}")
        winner = min(validation_scores, key=validation_scores.get)
        model = models[winner]
        predicted = predict_concentrations(model, features.loc[test])

    scored, subs = aqi_from_concentrations(predicted)
    actual = actual_aqi.loc[test]
    baseline = baseline_aqi.loc[test]
    for name, forecast in [(winner, scored), ("Past 24-hour AQI persistence", baseline)]:
        accuracy = aqi_category(actual).eq(aqi_category(forecast)).mean()
        print(f"Test {name}: AQI MAE {mean_absolute_error(actual, forecast):.2f}, "
              f"RMSE {root_mean_squared_error(actual, forecast):.2f}, category accuracy {accuracy:.1%}")
    for name, mask in [("train", training), ("validation", validation), ("test", test)]:
        local = issue[mask].tz_convert("Asia/Kolkata")
        print(f"{name}: {mask.sum()} windows, {local.min()} to {local.max()}")

    output = pd.DataFrame({"target_end_utc": target_end[test], "actual_aqi": actual,
                           "predicted_aqi": scored, "persistence_aqi": baseline,
                           "actual_category": aqi_category(actual),
                           "predicted_category": aqi_category(scored)})
    output = output.join(predicted.add_prefix("predicted_").add_suffix("_ug_m3"))
    output = output.join(subs.add_suffix("_subindex"))
    output.to_csv(predictions_path)
    model["estimator_name"] = winner
    joblib.dump(model, model_path, compress=3)


def forecast_latest(data, model_path):
    model = joblib.load(model_path)
    features, _, _ = prepare(data)
    latest = features.loc[:, model["feature_columns"]].tail(1)
    if latest.isna().any().any():
        raise ValueError("The forecast needs at least 169 consecutive source hours")
    with threadpool_limits(limits=2):
        concentrations = predict_concentrations(model, latest)
    aqi, subs = aqi_from_concentrations(concentrations)
    issue = latest.index[0].tz_convert("Asia/Kolkata")
    end = issue + pd.Timedelta(hours=HORIZON)
    print(f"Forecast window (Delhi time): {issue} to {end}")
    print(f"AQI {int(aqi.iloc[0])} ({aqi_category(aqi).iloc[0]})")
    print(pd.concat([concentrations.T.rename(columns={latest.index[0]: "ug/m³"}),
                     subs.T.rename(columns={latest.index[0]: "AQI sub-index"})], axis=1).round(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("delhi_hourly_continuous.csv"))
    parser.add_argument("--model", type=Path, default=Path("delhi_aqi_model.joblib"))
    parser.add_argument("--predictions", type=Path, default=Path("delhi_aqi_test_predictions.csv"))
    parser.add_argument("--predict", action="store_true", help="Forecast from the latest source hour")
    args = parser.parse_args()
    hourly = pd.read_csv(args.source)
    if args.predict:
        forecast_latest(hourly, args.model)
    else:
        train(hourly, args.model, args.predictions)
