"""Generate a SYNTHETIC city_day.csv with the same columns as the Kaggle file.

For testing the code only - it contains no real measurements, so NEVER report results from it.

    python scripts/make_synthetic_data.py --out data/synthetic_city_day.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aqi import CATEGORIES, aqi_from_pollutants, category_name  # noqa: E402

CITIES = ["Delhi", "Mumbai", "Chennai", "Kolkata", "Lucknow", "Bengaluru", "Patna", "Jaipur"]


def make(n_cities: int = 8, start: str = "2015-01-01", end: str = "2020-07-01", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    season = np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - 15) / 365.25)   # winter peak
    frames = []
    for ci, city in enumerate(CITIES[:n_cities]):
        base = rng.uniform(40, 120)
        ar = np.zeros(n)
        eps = rng.normal(0, 1, n)
        for t in range(1, n):
            ar[t] = 0.85 * ar[t - 1] + 0.5 * eps[t]
        level = np.clip(base * (1 + 0.55 * season + 0.35 * ar), 4, None)
        df = pd.DataFrame({"City": city, "Date": dates})
        df["PM2.5"] = level * rng.lognormal(0, 0.12, n)
        df["PM10"] = df["PM2.5"] * rng.uniform(1.5, 2.1) * rng.lognormal(0, 0.1, n)
        df["NO"] = 0.15 * level * rng.lognormal(0, 0.3, n)
        df["NO2"] = 0.30 * level * rng.lognormal(0, 0.2, n)
        df["NOx"] = df["NO"] + df["NO2"]
        df["NH3"] = 0.25 * level * rng.lognormal(0, 0.3, n)
        df["CO"] = 0.012 * level * rng.lognormal(0, 0.25, n)
        df["SO2"] = 0.15 * level * rng.lognormal(0, 0.3, n)
        df["O3"] = 25 + 30 * (1 - season) / 2 + rng.normal(0, 8, n)
        df["Benzene"] = 0.02 * level * rng.lognormal(0, 0.4, n)
        df["Toluene"] = 0.05 * level * rng.lognormal(0, 0.4, n)
        df["Xylene"] = 0.02 * level * rng.lognormal(0, 0.4, n)
        aqi, _ = aqi_from_pollutants(df)
        df["AQI"] = np.clip(aqi + rng.normal(0, 8, n), 10, 500)
        # a few impossible readings, like real sensors produce
        bad = rng.random(n) < 0.002
        df.loc[bad, "AQI"] = df.loc[bad, "AQI"] * 4

        # --- messiness: random gaps, block outages, a city without NH3, Xylene mostly empty
        for col in ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"]:
            df.loc[rng.random(n) < 0.04, col] = np.nan
        for _ in range(6):
            s = rng.integers(0, n - 15)
            df.loc[s:s + rng.integers(4, 14), ["PM10", "NH3", "Toluene"]] = np.nan
        if ci == 2:
            df["NH3"] = np.nan
        df.loc[rng.random(n) < 0.61, "Xylene"] = np.nan
        df.loc[rng.random(n) < 0.08, "AQI"] = np.nan
        if ci >= 6:                                    # some cities start later
            df = df[df["Date"] >= "2017-03-01"]
        frames.append(df[rng.random(len(df)) > 0.03])  # missing calendar days
    out = pd.concat(frames, ignore_index=True)
    out["AQI_Bucket"] = category_name(out["AQI"])
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    cols = ["City", "Date", "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
            "Benzene", "Toluene", "Xylene", "AQI", "AQI_Bucket"]
    return out[cols].round(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_city_day.csv")
    ap.add_argument("--cities", type=int, default=8)
    a = ap.parse_args()
    df = make(a.cities)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} synthetic rows to {a.out}  (categories: {CATEGORIES})")
