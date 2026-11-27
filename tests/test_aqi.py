import numpy as np
import pandas as pd

from src.aqi import aqi_from_pollutants, category_index, category_name, category_of, sub_indices


def test_category_boundaries():
    assert category_of(0) == "Good"
    assert category_of(50) == "Good"
    assert category_of(50.5) == "Satisfactory"
    assert category_of(100) == "Satisfactory"
    assert category_of(200) == "Moderate"
    assert category_of(300) == "Poor"
    assert category_of(400) == "Very Poor"
    assert category_of(401) == "Severe"
    assert category_of(500) == "Severe"


def test_missing_values_are_not_classified_as_severe():
    assert list(category_index([np.nan, 10])) == [-1, 0]
    assert category_name([np.nan])[0] is None


def test_sub_index_anchor_points():
    df = pd.DataFrame({"PM2.5": [0, 30, 60, 250], "PM10": [0, 50, 100, 430]})
    si = sub_indices(df)
    assert si["SI_PM2.5"].tolist() == [0, 50, 100, 400]
    assert si["SI_PM10"].tolist() == [0, 50, 100, 400]


def test_sub_index_is_monotonic_and_capped():
    conc = np.linspace(0, 5000, 200)
    si = sub_indices(pd.DataFrame({"PM2.5": conc}))["SI_PM2.5"].to_numpy()
    assert (np.diff(si) >= 0).all()
    assert si.max() == 500


def test_aqi_is_worst_sub_index_and_needs_three_pollutants_including_pm():
    df = pd.DataFrame({
        "PM2.5": [75, 75, np.nan], "SO2": [20, 20, 20], "NO2": [20, np.nan, 20], "CO": [0.5, 0.5, 0.5], "PM10": [np.nan] * 3,
    })
    aqi, dom = aqi_from_pollutants(df)
    assert aqi.iloc[0] == sub_indices(df)["SI_PM2.5"].iloc[0] and dom.iloc[0] == "PM2.5"
    assert aqi.iloc[1] > 0                      # PM2.5, SO2, CO = 3 pollutants incl. PM -> valid
    assert np.isnan(aqi.iloc[2])                # no PM pollutant -> rule fails
