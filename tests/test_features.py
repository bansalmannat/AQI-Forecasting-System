import numpy as np
import pandas as pd
import pytest

from src.cv import split_by_date, time_folds
from src.data import clean
from src.features import FORECAST_NUMERIC, build_features
from scripts.make_synthetic_data import make


@pytest.fixture(scope="module")
def feats():
    raw = make(n_cities=3, start="2016-01-01", end="2019-12-31", seed=1)
    raw["Date"] = pd.to_datetime(raw["Date"])
    clean_df, _ = clean(raw)
    return clean_df, build_features(clean_df)


def test_calendar_is_complete_and_sorted(feats):
    clean_df, _ = feats
    for _, g in clean_df.groupby("City"):
        assert (g["Date"].diff().dropna() == pd.Timedelta(days=1)).all()


def test_aqi_never_exceeds_official_scale(feats):
    clean_df, _ = feats
    assert clean_df["AQI"].max() <= 500


def test_target_is_the_future_and_lags_are_the_past(feats):
    _, f = feats
    g = f[f["City"] == f["City"].iloc[0]].reset_index(drop=True)
    pd.testing.assert_series_equal(g["target_h1"].iloc[:-1], g["AQI"].shift(-1).iloc[:-1], check_names=False)
    pd.testing.assert_series_equal(g["AQI_lag1"].iloc[1:], g["AQI"].shift(1).iloc[1:], check_names=False)


def test_features_at_day_t_do_not_depend_on_the_future(feats):
    """Change every AQI value AFTER day t: all features at day t must stay identical (no leakage)."""
    clean_df, f = feats
    t = pd.Timestamp("2018-06-15")
    changed = clean_df.copy()
    future = changed["Date"] > t
    changed.loc[future, "AQI"] = changed.loc[future, "AQI"] + 100
    f2 = build_features(changed)
    cols = [c for c in FORECAST_NUMERIC if c in f.columns]
    a = f[f["Date"] == t][cols].reset_index(drop=True)
    b = f2[f2["Date"] == t][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_time_folds_are_chronological_with_a_gap():
    dates = pd.date_range("2015-01-01", "2018-12-31").repeat(3)       # 3 cities per date
    folds = time_folds(dates, n_splits=3, gap_days=3)
    d = pd.Series(dates)
    for tr, va in folds:
        assert d.iloc[tr].max() + pd.Timedelta(days=3) <= d.iloc[va].min()
        assert not set(tr) & set(va)


def test_train_test_split_embargo():
    dates = pd.date_range("2018-12-01", "2019-02-01")
    tr, te = split_by_date(dates, horizon=3, train_end="2018-12-31")
    assert pd.Series(dates)[tr].max() == pd.Timestamp("2018-12-28")
    assert pd.Series(dates)[te].min() == pd.Timestamp("2019-01-01")
