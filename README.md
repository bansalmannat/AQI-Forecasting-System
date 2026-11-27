# Is the air safe? A live AQI dashboard + forecasting project for Indian cities

An easy-to-read dashboard that tells everyday people **how polluted the air is right now**, what to expect in the **next 2 days**, and **what to do about it for their health**, backed by a machine-learning project trained on 5 years of official records.

Statistical Machine Learning mini-project (Bennett University), Milestone 3.

## What you get

| For everyday users (tab: *Air now and next 2 days*) | |
|---|---|
| **Live AQI** | Current AQI for any Indian city (or search any town), computed with India's official CPCB method |
| **Auto-refresh** | Re-checks the data every 15 minutes by itself, plus a *Refresh now* button |
| **Health classification** | Six colour-coded levels (Good ... Severe) with a plain-language meaning |
| **2-day outlook** | Today, tomorrow and the day after, plus an interactive hour-by-hour chart |
| **Advice for you** | Pick who you are (child, senior, pregnant, asthma/heart/lung, outdoor worker ...) and get tailored tips: going out, exercise, mask, home, travel |
| **Cleanest time to go out** | The best 3-hour slot in the next day |
| **Main pollutant** | Which pollutant is causing the problem, in plain words |
| **Compare cities** | Live ranking and map of 16 major cities |
| **Try it yourself** | Sliders to see how each pollutant changes the AQI |
| **Demo mode** | Works with no internet (clearly labelled as made-up data) |

| For evaluators (tab: *History and our AI*) | |
|---|---|
| **Worst months** | Interactive heatmap from 2015-2020 CPCB records |
| **Test the AI on past days** | Forecast 3 days ahead from a past date the model never saw, and compare with reality |
| **AI scorecard** | Plain-language accuracy plus the full evaluation tables (baselines, cross-validation, per-city errors) |

## Where the live numbers come from (be upfront about this)

Free, no-signup service **Open-Meteo**, which provides Copernicus **CAMS** atmospheric-model data. The dashboard converts pollutant levels to an Indian AQI with the CPCB rules (worst pollutant wins; 24-hour averages for dust, NO2, SO2; 8-hour averages for CO and ozone).

* These are **model estimates** for a grid of roughly 45 km, not a street-level monitor, so they can differ from the monitor near you.
* The provider publishes new model runs about twice a day. We **check every 15 minutes**, but numbers only change when something new is published.
* The live 2-day outlook is the atmospheric model's forecast converted to AQI. The **machine-learning models** (trained on CPCB ground records) power the *History and our AI* tab. Bringing them into the live view would need bias-correction against ground stations (future work).

## Quick start (Windows / Anaconda)

```bash
cd path\to\aqi_forecast_project
pip install -r requirements.txt

# A) the live dashboard needs only internet (no dataset, no training)
streamlit run app\streamlit_app.py

# B) to unlock the "History and our AI" tab and get your evaluation numbers:
#    1. put city_day.csv (Kaggle: "Air Quality Data in India") into the data\ folder
#    2. train + evaluate (about 10-25 min; add --fast for a ~5 min quick run)
python -m src.train
#    3. restart the dashboard

# C) automated tests (use fake data, no internet needed)
pytest
```
No internet? Switch on **Demo mode** in the left menu.
Notebook walkthrough: open `notebooks/AQI_Final_Project.ipynb` in Jupyter (run `python -m src.train` first).

## How it works

```mermaid
flowchart LR
    A[city_day.csv] --> B[Clean<br/>src/data.py]
    B --> C[Features + targets<br/>src/features.py]
    D[CPCB formula<br/>src/aqi.py] --> C
    C --> E[Train + compare models<br/>src/train.py]
    E --> F[(models/*.joblib)]
    E --> G[(reports: metrics, plots)]
    F --> H[Forecaster<br/>src/predict.py]
    H --> I[Streamlit dashboard<br/>app/streamlit_app.py]
    G --> I
    L[Open-Meteo live data<br/>src/live.py] --> D
    L --> I
```

## Design decisions (and why)

1. **Forecasting, not just estimating.** Milestone 2 estimated *today's* AQI from *today's* pollutants. Because the official AQI is itself computed from those pollutants, that is partly circular. The final project predicts the **future** AQI.
2. **Chronological split, never random.** Train on 2015-2018, test on 2019-2020, with a 3-day embargo so training targets never overlap the test period. Random splits would leak the future.
3. **No leakage in preprocessing.** Imputation, scaling and encoding live inside the sklearn `Pipeline`, so they are learned from training data only. Gaps are filled from the past only. A unit test proves features at day *t* never depend on later data.
4. **Baselines first.** Persistence ("tomorrow = today"), climatology (city-month average) and the CPCB formula. A model that does not beat persistence adds no forecasting value.
5. **Model selection by time-based cross-validation** on the training years, *then* a single look at the test set.
6. **Domain features.** Sub-indices and the dominant pollutant come from the CPCB breakpoint table.
7. **Data-quality handling is logged.** Xylene dropped (~61% missing), AQI capped at the official 500, duplicate/negative values handled, calendar completed (so "yesterday" means yesterday).
8. **Metrics that match the use case.** MAE/RMSE/R2 for the number; category accuracy, within-one-category and *alert recall* (did we warn on Poor-or-worse days?) for the health message.

## Results

Run `python -m src.train`, then copy the numbers from `reports/leaderboard.csv` (also shown on the dashboard's *Model report* page).
Quote the **forecast_h1** rows: baseline MAE vs chosen-model MAE, and the alert recall. **Do not quote numbers produced from synthetic data.**

## Project structure

```
config.py                 paths and constants
src/aqi.py                CPCB categories, breakpoints, sub-indices, advisories
src/data.py               load + clean + data-quality report
src/features.py           lags, rolling stats, calendar, targets
src/cv.py                 time-based folds and chronological split
src/models.py             baselines, model zoo, tuning
src/evaluate.py           metrics and plots
src/train.py              end-to-end training CLI
src/predict.py            inference for the trained models (Forecaster)
src/live.py               live data download, CPCB-method AQI, 2-day outlook, demo data
src/advice.py             plain-language health advice by level and audience
src/locations.py          city coordinates
app/streamlit_app.py      dashboard (tabs)
app/ui.py                 cards and interactive charts
app/history.py            'History and our AI' tab
notebooks/                narrated walkthrough
tests/                    automated tests (leakage, live data, advice, app)
scripts/                  synthetic-data generator, notebook builder
docs/VIVA_GUIDE.md        explanations and likely questions
```

## Limitations

* Data ends in mid-2020; the COVID-19 lockdown (from late March 2020) changed pollution patterns.
* No weather (wind, humidity, rain) or fire/stubble-burning data yet; both strongly affect AQI.
* City-level daily averages hide neighbourhood differences.
* Educational project, not an official health advisory.

## Data

"Air Quality Data in India (2015-2020)" (Kaggle), compiled from CPCB monitoring. Not included in this repository.
