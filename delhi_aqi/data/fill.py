"""Fill Delhi hourly measurements using earlier observations and keep imputation flags."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from delhi_aqi.paths import CLEAN_HOURLY, CONTINUOUS_HOURLY


def fill_measurements(data):
    utc = pd.to_datetime(data["hour_utc"], utc=True)
    if utc.empty or utc.isna().any() or not utc.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Expected a continuous, ordered hourly grid")
    local_hour = utc.dt.tz_convert("Asia/Kolkata").dt.hour
    result = data.copy()
    for name in data.columns:
        if not name.endswith(("_median", "_circular_mean")):
            continue
        observed = data[name]
        if pd.isna(observed.iloc[0]):
            raise ValueError(f"{name} needs a first-hour observation for past-only filling")

        # Each group contains one entry per day at the same Delhi clock hour.
        def history(values, statistic):
            prior = values.groupby(local_hour).shift()
            groups = prior.groupby(local_hour)
            recent = groups.transform(lambda series: getattr(series.rolling(28, min_periods=1), statistic)())
            older = groups.transform(lambda series: getattr(series.expanding(), statistic)())
            return recent.fillna(older)

        if name.endswith("_circular_mean"):
            radians = np.deg2rad(observed)
            east = history(np.sin(radians), "mean")
            north = history(np.cos(radians), "mean")
            angle = np.rad2deg(np.arctan2(east, north)) % 360
            estimate = (angle % 360).where(np.hypot(east, north) > 1e-12)
        else:
            estimate = history(observed, "median")

        result[name] = observed.fillna(estimate).fillna(observed.ffill())
        result[f"{name}_imputed"] = observed.isna()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CLEAN_HOURLY)
    parser.add_argument("--output", type=Path, default=CONTINUOUS_HOURLY)
    args = parser.parse_args()
    fill_measurements(pd.read_csv(args.source)).to_csv(args.output, index=False)
