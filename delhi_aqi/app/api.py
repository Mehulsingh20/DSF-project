"""Serve the trained Delhi AQI model and its held-out evaluation."""

import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Thread
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from delhi_aqi.data.refresh import refresh_from_environment
from delhi_aqi.modeling.aqi import aqi_category, forecast_payload
from delhi_aqi.paths import AQI_MODEL, AQI_PREDICTIONS, CONTINUOUS_HOURLY


artifact_directory = os.environ.get("AQI_DATA_DIR")
if artifact_directory:
    directory = Path(artifact_directory)
    CONTINUOUS_HOURLY = directory / CONTINUOUS_HOURLY.name
    AQI_MODEL = directory / AQI_MODEL.name
    AQI_PREDICTIONS = directory / AQI_PREDICTIONS.name
TZ = "Asia/Kolkata"
logger = logging.getLogger("uvicorn.error")


def refresh_on_startup():
    try:
        result = refresh_from_environment()
        if result is not None:
            logger.info("Published refreshed AQI forecast through %s.", result["window_end"])
    except Exception:
        logger.exception("OpenAQ startup refresh failed. The last published forecast remains available.")


@asynccontextmanager
async def lifespan(app):
    if os.environ.get("OPENAQ_API_KEY"):
        Thread(target=refresh_on_startup, name="openaq-refresh", daemon=True).start()
    else:
        logger.warning("OpenAQ startup refresh skipped. OPENAQ_API_KEY is missing.")
    yield


app = FastAPI(title="Delhi Air Forecast", version="1.0", lifespan=lifespan)


def file_revision(path):
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=1)
def forecast_snapshot(source_revision, model_revision):
    hourly = pd.read_csv(source_revision[0])
    bundle = joblib.load(model_revision[0])
    return forecast_payload(hourly, bundle)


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
