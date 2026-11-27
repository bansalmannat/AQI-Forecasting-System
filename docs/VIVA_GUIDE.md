# Viva guide: explain every decision in your own words

Use this to understand the project, not to memorise it. Fill the `[ ]` with YOUR numbers from `reports/leaderboard.csv`.

## The 60-second story
"Official sources tell people today's AQI but not what is coming. We built a pipeline that forecasts the AQI 1-3 days ahead for 26 cities, tells people the health category, and shows how uncertain the forecast is. We evaluated it honestly: chronological test set, comparison with simple baselines, and checks for data leakage. Our next-day forecast has a typical error of [ ] AQI points versus [ ] for 'tomorrow equals today'."

## What changed since Milestone 2 (and why)
| Milestone 2 | Final | Why |
|---|---|---|
| Random 80/20 split | Chronological split + embargo | Random splits let the model peek at the future |
| Median imputation on the whole dataset | Past-only fill + imputation learned inside the pipeline | The old way leaked future information |
| Estimate today's AQI from today's pollutants | Forecast 1-3 days ahead | The old task was partly circular (AQI is computed from those pollutants) |
| R2 / RMSE only | + baselines, CV, category and alert metrics | A good R2 means nothing without a baseline |
| AQI up to ~2000 kept | Capped at the official 500 | Values above 500 are outside the scale |

## The live dashboard: questions you should be able to answer

**Where does the live data come from?** Open-Meteo's air-quality service (Copernicus CAMS atmospheric model). Free, no key. It gives pollutant concentrations for the last 2 days and the next 3 days.

**How do you get an Indian AQI from it?** CPCB's method: sub-index per pollutant from the breakpoint table, AQI = the worst one. PM2.5, PM10, NO2, SO2 use 24-hour averages; CO and ozone use 8-hour averages. Daily outlook: 24-hour means (highest 8-hour mean for CO and ozone).

**Is it really real time? Why refresh every 15 minutes?** The page checks every 15 minutes (Streamlit `fragment` with `run_every`, and a cache that expires just before each check). The provider only publishes new model runs about twice a day and interpolates hourly values, so numbers change when new data is published. Say this openly.

**Why not use your ML model for the live forecast?** Our models learned from ground-station (CPCB) data. The live feed is a coarse (about 45 km) atmospheric model and is biased relative to ground monitors, so feeding it into our models would be wrong without calibration. Calibrating against CPCB history is our next step. Until then the live outlook is the atmospheric model's forecast, and our ML is evaluated on real past days in the *History and our AI* tab.

**What if the internet or the service is down?** The app falls back to the last saved download (shown with a warning), and *Demo mode* shows clearly labelled made-up data.

**How is the health advice decided?** One rule: the six CPCB categories map to plain-language advice; children, seniors, pregnant women and people with asthma/heart/lung conditions get the advice of the next worse category. General guidance, not medical advice.

## Questions about the machine-learning part

**Why is AQI not a straight-line function of the pollutants?** CPCB takes the *worst* pollutant's sub-index. A maximum is piecewise: whichever pollutant is worst takes over. Trees handle this better than a straight line.

**What is leakage and how did you prevent it?** Leakage = the model using information it would not have at prediction time. We (1) split by date, (2) leave a 3-day gap because forecast targets reach 3 days ahead, (3) fit imputers/scalers only on training data, (4) use only past values for lags, (5) wrote a test: change all future AQI values and check today's features do not change.

**Why compare against persistence?** It is the simplest forecast ("tomorrow = today"). AQI changes slowly day to day, so it is a strong baseline. If our model cannot beat it, it is not useful.

**Why time-based cross-validation?** Ordinary K-fold mixes past and future. Ours uses expanding windows: train on earlier years, validate on the next block.

**Why did you choose [model] as the winner?** It had the lowest cross-validated MAE on the training years (not the test set). We only then reported test scores.

**What do MAE, RMSE and R2 mean?** MAE = average size of the error in AQI points. RMSE = same, but punishes big misses more. R2 = share of AQI's variation explained (but it flatters time series, so we also use baselines).

**Why does Ridge/linear still matter?** It is the interpretable statistical baseline. If it is close to the ensembles, the extra complexity is not buying much.

**What is the 80% range on the dashboard?** The 10th and 90th percentiles of past forecast errors on the test data, added to the forecast. About 80% of past errors fell inside it.

**What is "alert recall"?** Of all days that really were Poor or worse (AQI above 200), what share did we also predict as Poor or worse. Missing a bad-air day is worse than a false alarm.

**Where does it fail?** Look at `reports/figures/city_error_h1.png` and the per-year table: cities with little data, sudden events (Diwali, stubble burning), and 2020 (COVID lockdown changed the pattern). We have no weather data.

**Is the CPCB formula in your code exact?** It is the official breakpoint table with linear interpolation; the open-ended Severe band is extrapolated and capped at 500. We use it as a feature and as a baseline, and the notebook prints how closely it matches the reported AQI.

**What would you add with more time?** Weather (wind, humidity, rain), fire counts, hourly data, quantile models for proper probabilistic forecasts, per-station data.

## Be honest about
* The data stops mid-2020. This is a demonstration on historical data, not a live service.
* Results from `data/synthetic_*.csv` are only for testing the code; never present them.
* You used AI assistance for code and documentation. Make sure you can run every part, explain every file, and answer questions about it unaided.

## Practice tasks (do these before the viva)
1. Run `python -m src.train --fast`, then open `reports/leaderboard.csv` and explain each column.
2. Change `TRAIN_END` in `config.py` to `2017-12-31`, retrain, and explain what changed.
3. In `tests/test_features.py` find the leakage test and explain line by line what it proves.
4. On the dashboard, pick a very bad day and compare the forecast with "what actually happened".
