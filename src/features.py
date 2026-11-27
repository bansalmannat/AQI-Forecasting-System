"""Feature engineering: everything is computed per city and uses only information available at day t.

Two tasks share these features:
* NOWCAST  - estimate today's AQI from today's pollutant readings (what the Milestone 2 model did)
* FORECAST - predict the AQI h days ahead (h = 1, 2, 3) from today's readings and recent history

Leakage rules followed here:
* lags use .shift(k) with k > 0 (the past), rolling windows end at day t
* targets use .shift(-h) and are the only columns that look forward
* the CPCB sub-index features use only day-t pollutant concentrations
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import CPCB_POLLUTANTS, HORIZONS, POLLUTANTS
from src.aqi import aqi_from_pollutants, sub_indices

AQI_LAGS = [1, 2, 3, 7]
ROLL_WINDOWS = [3, 7]
LAGGED_POLLUTANTS = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]

CALENDAR_FEATURES = ["month_sin", "month_cos", "doy_sin", "doy_cos", "dow", "is_weekend"]
SUBINDEX_FEATURES = [f"SI_{p}" for p in CPCB_POLLUTANTS]
HISTORY_FEATURES = (
    [f"AQI_lag{k}" for k in AQI_LAGS]
    + [f"AQI_roll{w}" for w in ROLL_WINDOWS]
    + ["AQI_std7", "AQI_trend", "AQI_proxy_lag1"]
    + [f"{p}_lag1" for p in LAGGED_POLLUTANTS]
)

# Nowcast: pollutants + season only (no AQI history, no formula) -> an honest "estimate AQI from sensors" model
NOWCAST_NUMERIC = POLLUTANTS + CALENDAR_FEATURES
NOWCAST_CATEGORICAL = ["City"]

# Forecast: sensors today + CPCB sub-indices + recent history + season
FORECAST_NUMERIC = (
    POLLUTANTS + SUBINDEX_FEATURES + ["AQI_t", "AQI_proxy"] + HISTORY_FEATURES + CALENDAR_FEATURES
)
FORECAST_CATEGORICAL = ["City", "dominant"]


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Season / weekday features from the `Date` column (cyclical encoding for month and day-of-year)."""
    d = pd.to_datetime(df["Date"])
    df = df.copy()
    df["month_sin"] = np.sin(2 * np.pi * d.dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * d.dt.month / 12)
    df["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    df["dow"] = d.dt.dayofweek
    df["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    return df


def build_features(df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Add features and targets.  Input must come from `src.data.clean` (calendar-complete)."""
    out = df.sort_values(["City", "Date"]).reset_index(drop=True).copy()
    out["AQI_t"] = out["AQI"]

    # --- domain knowledge: CPCB sub-indices, formula-based AQI and the dominant pollutant
    out = pd.concat([out, sub_indices(out)], axis=1)
    out["AQI_proxy"], dominant = aqi_from_pollutants(out)
    out["dominant"] = dominant.fillna("unknown").astype(str)

    def by_city(col):
        return out.groupby("City")[col]

    # --- history (strictly past)
    for k in AQI_LAGS:
        out[f"AQI_lag{k}"] = by_city("AQI").shift(k)
    for w in ROLL_WINDOWS:
        out[f"AQI_roll{w}"] = by_city("AQI").transform(lambda s, w=w: s.rolling(w, min_periods=2).mean())
    out["AQI_std7"] = by_city("AQI").transform(lambda s: s.rolling(7, min_periods=3).std())
    out["AQI_trend"] = out["AQI"] - out["AQI_lag1"]
    out["AQI_proxy_lag1"] = by_city("AQI_proxy").shift(1)
    for p in LAGGED_POLLUTANTS:
        out[f"{p}_lag1"] = by_city(p).shift(1)

    out = add_calendar(out)

    # --- targets (the only forward-looking columns)
    for h in horizons:
        out[f"target_h{h}"] = by_city("AQI").shift(-h)
    return out


def task_columns(task: str):
    """(numeric, categorical) feature names for 'nowcast' or 'forecast'."""
    if task == "nowcast":
        return NOWCAST_NUMERIC, NOWCAST_CATEGORICAL
    return FORECAST_NUMERIC, FORECAST_CATEGORICAL
