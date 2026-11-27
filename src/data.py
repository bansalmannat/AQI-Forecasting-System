"""Loading and cleaning the CPCB city-day dataset.

Cleaning steps (each one is logged in the data-quality report):
1. keep only the columns we model; drop Xylene (mostly empty) and AQI_Bucket (derived from AQI)
2. drop duplicate (City, Date) rows
3. impossible values -> missing (negative concentrations / AQI)
4. AQI above 500 is outside the official CPCB scale -> capped at 500
5. complete the calendar: every city gets one row per day, so "yesterday" always means yesterday
6. forward-fill pollutant gaps of at most FFILL_LIMIT days (uses past values only, so no leakage)

Remaining gaps are filled later, inside the sklearn pipeline, using medians learned from the
TRAINING data only.  AQI itself is never filled: it is our target.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import FFILL_LIMIT, POLLUTANTS
from src.aqi import AQI_MAX

REQUIRED_COLUMNS = ["City", "Date", "AQI"] + POLLUTANTS


def load_raw(path) -> pd.DataFrame:
    """Read the CSV and parse dates.  Raises a helpful error if the file or columns are missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download 'Air Quality Data in India (2015-2020)' from Kaggle, unzip it and copy "
            "city_day.csv into the project's data/ folder."
        )
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"city_day.csv is missing expected columns: {missing}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.dropna(subset=["Date"])


def complete_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """One row per city per day between that city's first and last date (gaps become NaN)."""
    frames = []
    for city, g in df.groupby("City", sort=True):
        g = g.drop_duplicates("Date").set_index("Date").sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full)
        g["City"] = city
        g.index.name = "Date"
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)


def clean(raw: pd.DataFrame):
    """Return (clean_df, report).  `report` is a JSON-serialisable data-quality summary."""
    report: dict = {"raw_rows": int(len(raw)), "raw_cities": int(raw["City"].nunique())}
    df = raw[["City", "Date", "AQI"] + POLLUTANTS].copy()

    before = len(df)
    df = df.drop_duplicates(["City", "Date"], keep="last")
    report["duplicate_rows_removed"] = int(before - len(df))

    negatives = 0
    for col in POLLUTANTS + ["AQI"]:
        bad = df[col] < 0
        negatives += int(bad.sum())
        df.loc[bad, col] = np.nan
    report["negative_values_set_to_missing"] = negatives

    over = df["AQI"] > AQI_MAX
    report["aqi_above_500_capped"] = int(over.sum())
    report["raw_aqi_max"] = float(df["AQI"].max())
    df.loc[over, "AQI"] = AQI_MAX

    report["pct_missing_before_filling"] = {
        c: round(float(df[c].isna().mean() * 100), 1) for c in ["AQI"] + POLLUTANTS
    }

    df = complete_calendar(df).sort_values(["City", "Date"]).reset_index(drop=True)
    report["rows_after_calendar_completion"] = int(len(df))

    df[POLLUTANTS] = df.groupby("City")[POLLUTANTS].ffill(limit=FFILL_LIMIT)

    report["pct_missing_after_short_gap_fill"] = {
        c: round(float(df[c].isna().mean() * 100), 1) for c in ["AQI"] + POLLUTANTS
    }
    report["rows_with_known_aqi"] = int(df["AQI"].notna().sum())
    report["cities"] = sorted(df["City"].unique().tolist())
    report["date_min"] = str(df["Date"].min().date())
    report["date_max"] = str(df["Date"].max().date())
    return df, report
