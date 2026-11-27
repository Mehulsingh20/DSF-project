"""Default project locations, independent of the current working directory."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
HOURLY = PROCESSED_DATA / "delhi_hourly.csv"
CLEAN_HOURLY = PROCESSED_DATA / "delhi_hourly_clean.csv"
CONTINUOUS_HOURLY = PROCESSED_DATA / "delhi_hourly_continuous.csv"

MODELS = PROJECT_ROOT / "artifacts" / "models"
EVALUATION = PROJECT_ROOT / "artifacts" / "evaluation"
AQI_MODEL = MODELS / "delhi_aqi_model.joblib"
AQI_PREDICTIONS = EVALUATION / "delhi_aqi_test_predictions.csv"
