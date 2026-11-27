"""Serve the trained Delhi AQI model and its held-out evaluation."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from delhi_aqi.modeling.aqi import aqi_category, aqi_from_concentrations, prepare, predict_concentrations

from delhi_aqi.paths import AQI_MODEL, AQI_PREDICTIONS, CONTINUOUS_HOURLY


artifact_directory = os.environ.get("AQI_DATA_DIR")
if artifact_directory:
    directory = Path(artifact_directory)
    CONTINUOUS_HOURLY = directory / CONTINUOUS_HOURLY.name
    AQI_MODEL = directory / AQI_MODEL.name
    AQI_PREDICTIONS = directory / AQI_PREDICTIONS.name
TZ = "Asia/Kolkata"
app = FastAPI(title="Delhi Air Forecast", version="1.0")


def file_revision(path):
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=1)
def forecast_snapshot(source_revision, model_revision):
    hourly = pd.read_csv(source_revision[0]).tail(169)
    bundle = joblib.load(model_revision[0])
    features, _, _ = prepare(hourly)
    latest = features.loc[:, bundle["feature_columns"]].tail(1)
    if latest.empty or latest.isna().any().any():
        raise ValueError("At least 169 consecutive source hours are required.")
    concentrations = predict_concentrations(bundle, latest)
    score, subindices = aqi_from_concentrations(concentrations)
    if not np.isfinite(score.iloc[0]):
        raise ValueError("The model did not produce a valid AQI.")
    issue = latest.index[0].tz_convert(TZ)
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


@lru_cache(maxsize=1)
def evaluation_snapshot(revision):
    data = pd.read_csv(revision[0])
    if data.empty:
        raise ValueError("Held-out evaluation has no forecasts.")
    data["target_end"] = pd.to_datetime(data["target_end_utc"], utc=True).dt.tz_convert(TZ)
    data = data.sort_values("target_end")
    actual = data["actual_aqi"]
    metrics = {}
    for name, column in (("model", "predicted_aqi"), ("persistence", "persistence_aqi")):
        estimate = data[column]
        metrics[name] = {
            "mae": round(mean_absolute_error(actual, estimate), 2),
            "rmse": round(root_mean_squared_error(actual, estimate), 2),
            "category_accuracy": round(float(aqi_category(actual).eq(aqi_category(estimate)).mean()), 4),
        }
    return data, metrics


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/forecast")
def forecast():
    """Return the next 24-hour AQI forecast from the latest dataset hour."""
    try:
        return forecast_snapshot(
            file_revision(CONTINUOUS_HOURLY),
            file_revision(AQI_MODEL),
        )
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail="Forecast artifacts are unavailable or invalid.") from error


@app.get("/evaluation")
def evaluation(days: Annotated[int, Query(ge=1, le=90)] = 7):
    """Return full holdout metrics and a selectable trailing chart window."""
    try:
        data, metrics = evaluation_snapshot(file_revision(AQI_PREDICTIONS))
        latest = data["target_end"].iloc[-1]
        recent = data.loc[data["target_end"] > latest - pd.Timedelta(days=days)]
        series = recent[["target_end", "actual_aqi", "predicted_aqi", "persistence_aqi"]].copy()
        series["target_end"] = series["target_end"].map(pd.Timestamp.isoformat)
        return {
            "windows": len(data),
            "first_target_end": data["target_end"].iloc[0].isoformat(),
            "last_target_end": latest.isoformat(),
            "metrics": metrics,
            "series": series.to_dict(orient="records"),
        }
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail="Evaluation data is unavailable or invalid.") from error
