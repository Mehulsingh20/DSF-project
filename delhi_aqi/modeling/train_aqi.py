"""Forecast the CPCB-style AQI of the next 24 hours from Delhi's hourly aggregates."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from delhi_aqi.modeling.aqi import (
    HORIZON, POLLUTANTS, add_history_features, aqi_category, aqi_from_concentrations,
    predict_concentrations, prepare,
)
from delhi_aqi.paths import AQI_MODEL, AQI_PREDICTIONS, CONTINUOUS_HOURLY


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
    base_features, targets, past = prepare(data, extended=False)
    features = add_history_features(base_features)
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
    with threadpool_limits(limits=2):
        ridge = fit_model(base_features, targets, training, lambda: Ridge(alpha=10))
        boosting = fit_model(features, targets, training, lambda: HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=230, max_leaf_nodes=9, min_samples_leaf=90,
            learning_rate=0.045, early_stopping=False, random_state=42,
        ))
        blend = {
            "members": (ridge, boosting),
            "feature_columns": list(features.columns),
            "horizon_hours": HORIZON,
        }
        models = {"Ridge": ridge, "Ridge + gradient boosting": blend}
        actual_validation = actual_aqi.loc[validation]
        validation_scores = {}
        for name, candidate in models.items():
            predicted = predict_concentrations(candidate, features.loc[validation])
            score, _ = aqi_from_concentrations(predicted)
            mae = mean_absolute_error(actual_validation, score)
            accuracy = aqi_category(actual_validation).eq(aqi_category(score)).mean()
            validation_scores[name] = (mae, accuracy)
            print(f"Validation {name}: AQI MAE {mae:.2f}, category accuracy {accuracy:.1%}")

        original_mae, original_accuracy = validation_scores["Ridge"]
        blend_mae, blend_accuracy = validation_scores["Ridge + gradient boosting"]
        winner = "Ridge + gradient boosting" if (
            blend_mae < original_mae and blend_accuracy >= original_accuracy
        ) else "Ridge"
        model = models[winner]
        predicted = predict_concentrations(model, features.loc[test])
        ridge_prediction, _ = aqi_from_concentrations(predict_concentrations(ridge, features.loc[test]))

    scored, subs = aqi_from_concentrations(predicted)
    actual = actual_aqi.loc[test]
    baseline = baseline_aqi.loc[test]
    comparisons = [(winner, scored), ("Past 24-hour AQI persistence", baseline)]
    if winner != "Ridge":
        comparisons.insert(1, ("Ridge", ridge_prediction))
    for name, forecast in comparisons:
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
    parser.add_argument("--source", type=Path, default=CONTINUOUS_HOURLY)
    parser.add_argument("--model", type=Path, default=AQI_MODEL)
    parser.add_argument("--predictions", type=Path, default=AQI_PREDICTIONS)
    parser.add_argument("--predict", action="store_true", help="Forecast from the latest source hour")
    args = parser.parse_args()
    hourly = pd.read_csv(args.source)
    if args.predict:
        forecast_latest(hourly, args.model)
    else:
        train(hourly, args.model, args.predictions)
