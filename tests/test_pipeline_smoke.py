"""End-to-end smoke test on SYNTHETIC data: train -> save -> load -> forecast."""
import json

import pandas as pd
import pytest

from scripts.make_synthetic_data import make
from src import train
from src.predict import Forecaster


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("aqi")
    data = root / "city_day.csv"
    make(n_cities=3, seed=3).to_csv(data, index=False)
    out = train.run(data, root / "models", root / "reports", fast=True, log=lambda *_: None)
    return root, data, out


def test_artifacts_are_written(trained):
    root, _, _ = trained
    for f in ["models/nowcast.joblib", "models/forecast_h1.joblib", "models/metadata.json",
              "reports/leaderboard.csv", "reports/metrics.json", "reports/figures/confusion_h1.png"]:
        assert (root / f).exists(), f
    json.loads((root / "reports/metrics.json").read_text())      # valid JSON


def test_learned_models_beat_the_naive_baselines(trained):
    _, _, out = trained
    lb = out["leaderboard"]
    h1 = lb[lb["task"] == "forecast_h1"].set_index("model")
    assert h1.loc[h1["chosen"], "MAE"].iloc[0] < h1.loc["Persistence", "MAE"]


def test_forecaster_returns_sane_output(trained):
    root, data, _ = trained
    fc = Forecaster(data, root / "models")
    res = fc.forecast(fc.cities[0], "2019-06-01")
    assert len(res) == 3
    assert res["forecast_aqi"].between(0, 500).all()
    assert (res["low"] <= res["forecast_aqi"]).all() and (res["forecast_aqi"] <= res["high"]).all()
    est = fc.nowcast(fc.cities[0], 12, {"PM2.5": 200, "PM10": 300, "NO2": 50})
    assert 0 <= est["ml_estimate"] <= 500
