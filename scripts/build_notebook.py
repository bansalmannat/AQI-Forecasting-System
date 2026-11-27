"""Builds notebooks/AQI_Final_Project.ipynb (run once: python scripts/build_notebook.py)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md("""# AQI Forecasting for Indian Cities: Final Project Walkthrough
**Statistical Machine Learning mini-project, Milestone 3**

This notebook walks through the whole project in the order we would explain it in the viva:
data -> cleaning -> exploration -> features -> models -> evaluation -> forecast demo.
The heavy lifting lives in the `src/` package (tested with `pytest`); this notebook calls it and explains each step.

> Before running: put `city_day.csv` in `data/` and run `python -m src.train` once (it saves models and reports)."""))

C.append(code("""import sys; sys.path.insert(0, "..")
import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import Image, display

import config
from src.data import load_raw, clean
from src.features import build_features, FORECAST_NUMERIC
from src.aqi import aqi_from_pollutants, category_name, CATEGORIES
from src.predict import Forecaster
pd.set_option("display.max_columns", 30); sns.set_theme(style="whitegrid")"""))

C.append(md("## 1. Data and cleaning\nEvery cleaning decision is logged. Two things changed since Milestone 2:\n"
            "* AQI above **500** is outside the official CPCB scale, so it is capped (a data-quality finding).\n"
            "* Missing pollutant values are **no longer filled with dataset-wide medians** (that leaks future information into the past). "
            "Short gaps are forward-filled from the past; everything else is imputed inside the model pipeline using training data only."))
C.append(code("""raw = load_raw(config.DATA_PATH)
clean_df, dq = clean(raw)
print(f"{dq['raw_rows']:,} raw rows | {len(dq['cities'])} cities | {dq['date_min']} to {dq['date_max']}")
print("AQI values above 500 capped:", dq["aqi_above_500_capped"], "| largest raw AQI:", dq["raw_aqi_max"])
print("Duplicate rows removed:", dq["duplicate_rows_removed"])
pd.DataFrame({"missing % (raw)": dq["pct_missing_before_filling"],
              "missing % (after short-gap fill)": dq["pct_missing_after_short_gap_fill"]}).T"""))

C.append(md("## 2. Exploratory analysis"))
C.append(code("""eda = clean_df.dropna(subset=["AQI"]).copy()
eda["month"] = eda["Date"].dt.month
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(eda["AQI"], bins=50, kde=True, ax=ax[0]); ax[0].set_title("AQI distribution (right-skewed)")
heat = eda.pivot_table(index="City", columns="month", values="AQI", aggfunc="mean")
sns.heatmap(heat, cmap="YlOrRd", ax=ax[1], cbar_kws={"label": "mean AQI"}); ax[1].set_title("Seasonality: city x month")
plt.tight_layout(); plt.show()"""))
C.append(code("""corr = eda[config.POLLUTANTS + ["AQI"]].corr()["AQI"].drop("AQI").sort_values(ascending=False)
corr.plot.barh(figsize=(6, 4), color="#1F3A70").invert_yaxis(); plt.title("Correlation with AQI"); plt.show()"""))

C.append(md("## 3. Domain knowledge: the CPCB formula\nCPCB defines the AQI as the **worst pollutant sub-index**. "
            "We implemented the breakpoint table (`src/aqi.py`) and check how closely it reproduces the AQI in the data. "
            "This explains *why* AQI is a maximum (not a straight line) and gives us strong engineered features."))
C.append(code("""proxy, dominant = aqi_from_pollutants(clean_df)
both = pd.DataFrame({"reported": clean_df["AQI"], "formula": proxy}).dropna()
print(f"rows compared: {len(both):,}   correlation: {both.corr().iloc[0,1]:.3f}   mean abs difference: {(both.reported-both.formula).abs().mean():.1f} AQI points")
print("Dominant pollutant share of days:"); print(dominant.value_counts(normalize=True).round(3).head(7))"""))

C.append(md("## 4. Feature engineering (no leakage)\nFeatures at day *t* use only information up to day *t*: lags, rolling means, CPCB sub-indices, season. "
            "Targets (`target_h1..h3`) are the AQI 1-3 days ahead. A unit test proves that changing the future never changes today's features."))
C.append(code("""feats = build_features(clean_df)
print(f"{len(FORECAST_NUMERIC)} numeric features + City + dominant pollutant")
feats[feats.City == "Delhi"][["Date", "AQI", "AQI_lag1", "AQI_roll7", "AQI_proxy", "dominant", "target_h1"]].dropna().tail()"""))

C.append(md("## 5. Models and evaluation\nTraining is done by `python -m src.train`. It compares **baselines** (persistence, climatology, the CPCB formula) with "
            "**Ridge, Random Forest and Gradient Boosting**, selects the winner by **time-based cross-validation** on 2015-2018, and reports scores on a "
            "**chronological hold-out (2019-2020)** that was never used for any decision."))
C.append(code("""lb = pd.read_csv(config.REPORTS_DIR / "leaderboard.csv")
cols = ["model", "type", "cv_MAE", "MAE", "RMSE", "R2", "category_accuracy", "within_one_category", "alert_recall", "chosen"]
for task in lb["task"].unique():
    print("\\n" + task.upper()); display(lb[lb.task == task][cols].round(3).reset_index(drop=True))"""))
C.append(code("""fig_dir = config.REPORTS_DIR / "figures"
for name in ["model_comparison.png", "timeseries_h1.png", "confusion_h1.png", "importance_h1.png"]:
    if (fig_dir / name).exists(): display(Image(filename=str(fig_dir / name), width=620))"""))
C.append(md("**How to read this.** MAE is the typical error in AQI points. `alert_recall` is the share of *Poor-or-worse* days that the model warned about, "
            "which matters more for public health than R-squared. If a learned model does not beat *Persistence*, it has added no forecasting value."))
C.append(code("""m = json.loads((config.REPORTS_DIR / "metrics.json").read_text())
print("Per-year MAE (next-day forecast):"); display(pd.DataFrame(m["per_year_h1"]).round(2))
print("Direct classifier vs regress-then-bucket (next-day category):"); display(pd.DataFrame(m["classifier_vs_bucketed_h1"]).T.round(3))
print("Most important features:"); display(pd.DataFrame(m["top_features_h1"]).head(8).round(3))"""))

C.append(md("## 6. Forecast demo and backtest\nWe pretend to be at the end of a past day (after 2018, so the hold-out model never saw it), forecast the next 3 days with only the information available then, and compare with what really happened.\n\n*The live dashboard is a separate part: its 2-day outlook comes from an atmospheric model and is converted to AQI with the CPCB method (see `src/live.py`).*"))
C.append(code("""fc = Forecaster()
city = "Delhi" if "Delhi" in fc.cities else fc.cities[0]
dates = fc.available_dates(city); dates = dates[dates > fc.train_end]     # only days the hold-out model never saw
as_of = dates.iloc[len(dates) // 2]
res = fc.forecast(city, as_of, holdout=True)
display(res[["date", "forecast_aqi", "low", "high", "category", "actual_aqi"]])
hist = fc.history(city, res.attrs["base_date"], 40)
plt.figure(figsize=(9, 3.5)); plt.plot(hist.Date, hist.AQI, color="#1F3A70", label="observed")
plt.errorbar(res.date, res.forecast_aqi, yerr=[res.forecast_aqi-res.low, res.high-res.forecast_aqi], fmt="o", color="#B3262E", capsize=4, label="forecast (80% range)")
plt.scatter(res.date, res.actual_aqi, facecolors="none", edgecolors="#1F3A70", s=80, label="actual"); plt.legend(); plt.title(f"{city}: backtest from {res.attrs['base_date'].date()}"); plt.show()"""))
C.append(code("""fc.nowcast(city, 12, {"PM2.5": 180, "PM10": 320, "NO2": 60, "CO": 2.0, "SO2": 20, "O3": 30, "NH3": 25})"""))

C.append(md("""## 7. Conclusions and limitations
* The forecast adds value only if the chosen model beats **Persistence** in the table above; quote those numbers, not R-squared alone.
* Uncertainty grows with the horizon; the dashboard shows an empirical 80% range instead of a falsely precise number.
* Limits: data ends mid-2020 (COVID lockdown distorts 2020), no weather or fire data, city-level averages only.
* Next steps: add meteorology (wind, humidity, rain), neighbourhood-level stations, probabilistic (quantile) models."""))

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/AQI_Final_Project.ipynb")
print("notebook written")
