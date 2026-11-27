"""Inference layer used by the dashboard (and usable from a notebook).

    fc = Forecaster()
    fc.forecast("Delhi", "2019-12-10")      # 1-3 day outlook with uncertainty range
    fc.nowcast("Delhi", 12, {"PM2.5": 180}) # estimate AQI from pollutant readings
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import DATA_PATH, MODELS_DIR, POLLUTANTS
from src.aqi import AQI_MAX, ADVISORY, aqi_from_pollutants, category_of, sub_indices
from src.data import clean, load_raw
from src.features import add_calendar, build_features


class Forecaster:
    def __init__(self, data_path=DATA_PATH, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        meta_path = models_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError("No trained models found. Run `python -m src.train` first.")
        self.meta = json.loads(meta_path.read_text())
        tasks = ["nowcast"] + [f"forecast_h{h}" for h in self.meta["horizons"]]
        self.models = {t: joblib.load(models_dir / f"{t}.joblib") for t in tasks}
        # models trained only on the training years: use these to test forecasts on dates they never saw
        self.holdout_models = {t: joblib.load(models_dir / f"{t}_holdout.joblib")
                               for t in tasks if (models_dir / f"{t}_holdout.joblib").exists()}
        self.train_end = pd.Timestamp(self.meta["train_end"])
        clean_df, self.data_quality = clean(load_raw(data_path))
        self.feats = build_features(clean_df)
        self.cities = sorted(self.feats["City"].unique())

    # ------------------------------------------------------------------ data access
    def available_dates(self, city: str) -> pd.Series:
        d = self.feats[(self.feats["City"] == city) & self.feats["AQI_t"].notna()]["Date"]
        return d.sort_values().reset_index(drop=True)

    def history(self, city: str, as_of, days: int = 45) -> pd.DataFrame:
        as_of = pd.Timestamp(as_of)
        g = self.feats[(self.feats["City"] == city) & (self.feats["Date"] <= as_of)
                       & (self.feats["Date"] > as_of - pd.Timedelta(days=days))]
        return g[["Date", "AQI"]].reset_index(drop=True)

    # ------------------------------------------------------------------ forecast
    def forecast(self, city: str, as_of, holdout: bool = False) -> pd.DataFrame:
        """Forecast for the next days, using only information up to the end of `as_of`.

        holdout=True uses the models that were trained on the training years only, so dates after
        `train_end` are a fair test (the model has never seen them).
        """
        as_of = pd.Timestamp(as_of)
        models = self.holdout_models if (holdout and self.holdout_models) else self.models
        g = self.feats[(self.feats["City"] == city) & (self.feats["Date"] <= as_of) & self.feats["AQI_t"].notna()]
        if g.empty:
            raise ValueError(f"No AQI data for {city} on or before {as_of.date()}.")
        row = g.iloc[[-1]]
        base = row["Date"].iloc[0]
        lookup = self.feats[self.feats["City"] == city].set_index("Date")["AQI"]
        out = []
        for h in self.meta["horizons"]:
            task = f"forecast_h{h}"
            cols = self.meta["feature_columns"][task]
            X = row[cols["numeric"] + cols["categorical"]]
            pred = float(np.clip(models[task].predict(X)[0], 0, AQI_MAX))
            q = self.meta["residual_quantiles"][task]
            low, high = float(np.clip(pred + q["q10"], 0, AQI_MAX)), float(np.clip(pred + q["q90"], 0, AQI_MAX))
            date = base + pd.Timedelta(days=h)
            actual = lookup.get(date, np.nan)
            cat = category_of(pred)
            out.append({"horizon_days": h, "date": date, "forecast_aqi": round(pred), "low": round(low), "high": round(high),
                        "category": cat, "advisory": ADVISORY[cat],
                        "actual_aqi": None if pd.isna(actual) else float(actual),
                        "typical_error": round(self.meta["test_mae"][task], 1)})
        res = pd.DataFrame(out)
        res.attrs["base_date"] = base
        res.attrs["base_aqi"] = float(row["AQI_t"].iloc[0])
        return res

    # ------------------------------------------------------------------ nowcast / what-if
    def nowcast(self, city: str, month: int, readings: dict) -> dict:
        """Estimate AQI from the pollutant readings you provide (missing ones are imputed by the pipeline)."""
        row = {c: np.nan for c in POLLUTANTS}
        row.update({k: float(v) for k, v in readings.items() if k in row})
        df = pd.DataFrame([row])
        df["City"] = city
        df["Date"] = pd.Timestamp(2019, int(month), 15)
        df = add_calendar(df)
        cols = self.meta["feature_columns"]["nowcast"]
        ml = float(np.clip(self.models["nowcast"].predict(df[cols["numeric"] + cols["categorical"]])[0], 0, AQI_MAX))
        formula, dominant = aqi_from_pollutants(df)
        formula_val = None if pd.isna(formula.iloc[0]) else float(formula.iloc[0])
        return {
            "ml_estimate": ml, "ml_category": category_of(ml),
            "formula_estimate": formula_val,
            "formula_category": None if formula_val is None else category_of(formula_val),
            "dominant_pollutant": None if pd.isna(dominant.iloc[0]) else str(dominant.iloc[0]),
            "sub_indices": sub_indices(df).iloc[0].rename(lambda s: s.replace("SI_", "")).dropna().to_dict(),
        }
