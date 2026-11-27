"""Train and evaluate a 24-hour Delhi PM2.5 forecast on the continuous hourly CSV."""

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

from delhi_aqi.modeling.features import PM25, forecast_features
from delhi_aqi.paths import CONTINUOUS_HOURLY, MODELS, PROCESSED_DATA


HORIZON = 24


def train(source, normalized, model_path):
    data = pd.read_csv(source)
    features = forecast_features(data)
    observed = data[PM25].where(~data[f"{PM25}_imputed"]).set_axis(features.index)
    target = observed.shift(-HORIZON)
    persistence = observed.ffill()
    target_end = features.index + pd.Timedelta(hours=HORIZON)
    validation_start = features.index[int(len(features) * 0.70)]
    test_start = features.index[int(len(features) * 0.85)]
    split = pd.Series("excluded", index=features.index)
    usable = features.notna().all(axis=1) & target.notna()
    split.loc[usable & (target_end < validation_start)] = "train"
    split.loc[usable & (features.index >= validation_start) & (target_end < test_start)] = "validation"
    split.loc[usable & (features.index >= test_start)] = "test"
    partitions = {name: split.eq(name) for name in ("train", "validation", "test")}
    if not all(mask.any() for mask in partitions.values()):
        raise ValueError("Each chronological split needs observed targets and complete features")

    training = partitions["train"]
    validation = partitions["validation"]
    test = partitions["test"]
    candidates = {
        "Ridge": Ridge(alpha=10),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=250, max_leaf_nodes=15, min_samples_leaf=30, learning_rate=0.04,
            early_stopping=False, random_state=42,
        ),
    }

    validation_scores = {}
    pipelines = {}
    with threadpool_limits(limits=2):
        for name, estimator in candidates.items():
            pipeline = make_pipeline(StandardScaler(), estimator)
            pipeline.fit(features.loc[training], target.loc[training])
            predictions = pipeline.predict(features.loc[validation]).clip(min=0)
            validation_scores[name] = mean_absolute_error(target.loc[validation], predictions)
            pipelines[name] = pipeline
        winner = min(validation_scores, key=validation_scores.get)
        model = pipelines[winner]
        predictions = model.predict(features.loc[test]).clip(min=0)

    def report(name, actual, predicted):
        print(f"{name}: MAE {mean_absolute_error(actual, predicted):.2f}, "
              f"RMSE {root_mean_squared_error(actual, predicted):.2f} µg/m³")

    for name, mask in partitions.items():
        dates = features.index[mask].tz_convert("Asia/Kolkata")
        print(f"{name}: {mask.sum()} examples, {dates.min()} to {dates.max()}")
    for name, score in validation_scores.items():
        print(f"Validation {name}: MAE {score:.2f} µg/m³")
    report("Validation persistence", target.loc[validation], persistence.loc[validation])
    report(f"Test {winner}", target.loc[test], predictions)
    report("Test persistence", target.loc[test], persistence.loc[test])

    scaler = model.named_steps["standardscaler"]
    selected = split.ne("excluded")
    export = pd.DataFrame(
        scaler.transform(features.loc[selected]), index=features.index[selected], columns=features.columns,
    )
    export.insert(0, "target_end_utc", target_end[selected])
    export.insert(1, "split", split.loc[selected])
    export["target_pm25_ug_m3"] = target.loc[selected]
    export.to_csv(normalized)
    joblib.dump({"pipeline": model, "feature_columns": list(features.columns),
                 "horizon_hours": HORIZON, "minimum_prediction": 0}, model_path, compress=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CONTINUOUS_HOURLY)
    parser.add_argument("--normalized", type=Path, default=PROCESSED_DATA / "delhi_pm25_normalized.csv")
    parser.add_argument("--model", type=Path, default=MODELS / "delhi_pm25_model.joblib")
    args = parser.parse_args()
    train(args.source, args.normalized, args.model)
