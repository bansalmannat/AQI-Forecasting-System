"""Domain logic for India's National AQI (CPCB).

* AQI categories and the 0-500 scale
* Pollutant breakpoints -> sub-indices.  CPCB defines the overall AQI as the
  HIGHEST (worst) pollutant sub-index, which is why the AQI-vs-pollutant relationship is
  a "maximum" and not a straight line.
* Plain-language health advisories.

The breakpoints below are the CPCB (2014) table, written as contiguous breakpoints and
interpolated linearly.  The Severe band is open-ended in the official table, so its upper
end is extrapolated (and the result is capped at 500).  The values are an approximation of the
official calculator, used here as an engineered feature and as a transparent baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import CPCB_POLLUTANTS

AQI_MAX = 500
CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_UPPER_BOUNDS = [50, 100, 200, 300, 400]      # Severe = above 400

CATEGORY_COLORS = {
    "Good": "#2E9E4F", "Satisfactory": "#8DC63F", "Moderate": "#F2C300",
    "Poor": "#F58220", "Very Poor": "#E53935", "Severe": "#7B1E3A",
}

ADVISORY = {
    "Good": "Air quality is good. Normal outdoor activity is fine.",
    "Satisfactory": "Acceptable for most people. Unusually sensitive people may feel minor discomfort.",
    "Moderate": "Children, older adults and people with lung or heart disease should reduce long outdoor exertion.",
    "Poor": "Most people may feel discomfort on prolonged exposure. Limit outdoor activity; sensitive groups should stay indoors.",
    "Very Poor": "Respiratory illness is possible on prolonged exposure. Avoid outdoor exertion and wear a well-fitted N95 mask outside.",
    "Severe": "Serious health effects even for healthy people. Stay indoors, keep windows closed and use an air purifier if available.",
}

# Contiguous breakpoints: concentration at which the AQI reaches 0, 50, 100, 200, 300, 400 and 500.
# Units: ug/m3 (CO in mg/m3).
AQI_AT_BREAKPOINT = [0, 50, 100, 200, 300, 400, 500]
BREAKPOINTS = {
    "PM10":  [0, 50, 100, 250, 350, 430, 510],
    "PM2.5": [0, 30, 60, 90, 120, 250, 380],
    "NO2":   [0, 40, 80, 180, 280, 400, 520],
    "SO2":   [0, 40, 80, 380, 800, 1600, 2400],
    "NH3":   [0, 200, 400, 800, 1200, 1800, 2400],
    "O3":    [0, 50, 100, 168, 208, 748, 1288],
    "CO":    [0, 1, 2, 10, 17, 34, 51],
}


def category_index(values) -> np.ndarray:
    """0 (Good) ... 5 (Severe); -1 where the value is missing."""
    arr = np.atleast_1d(np.asarray(values, dtype=float))
    idx = np.digitize(np.nan_to_num(arr, nan=0.0), CATEGORY_UPPER_BOUNDS, right=True)
    return np.where(np.isnan(arr), -1, idx)


def category_name(values) -> np.ndarray:
    return np.array([CATEGORIES[i] if i >= 0 else None for i in category_index(values)], dtype=object)


def category_of(value: float) -> str:
    return category_name([value])[0]


def sub_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Sub-index (0-500) for every CPCB pollutant column present in `df` (NaN if missing)."""
    out = pd.DataFrame(index=df.index)
    for p in CPCB_POLLUTANTS:
        if p in df.columns:
            out[f"SI_{p}"] = np.interp(df[p].to_numpy(dtype=float), BREAKPOINTS[p], AQI_AT_BREAKPOINT)
        else:
            out[f"SI_{p}"] = np.nan
    return out


def aqi_from_pollutants(df: pd.DataFrame):
    """CPCB rule: AQI = worst sub-index, valid only if >= 3 pollutants are available and one is PM.

    Returns (aqi, dominant_pollutant) as Series aligned with `df` (NaN where the rule fails).
    """
    si = sub_indices(df)
    n_valid = si.notna().sum(axis=1)
    has_pm = si[["SI_PM2.5", "SI_PM10"]].notna().any(axis=1)
    ok = (n_valid >= 3) & has_pm
    aqi = si.max(axis=1, skipna=True).where(ok)
    dominant = si.fillna(-1).idxmax(axis=1).str.replace("SI_", "", regex=False).where(ok)
    return aqi, dominant
