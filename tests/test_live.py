"""Tests for the live-data layer.  Nothing here needs the internet: network calls are faked."""
import json

import numpy as np
import pandas as pd
import pytest

from src import live


def make_payload(pm25=60.0, co_ug=1000.0, hours=120, start="2026-10-28T00:00", now="2026-10-30T14:15"):
    idx = pd.date_range(start, periods=hours, freq="h")
    flat = lambda v: [v] * hours
    return {
        "latitude": 28.6, "longitude": 77.2, "utc_offset_seconds": 19800, "timezone": "Asia/Kolkata",
        "hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in idx], "pm2_5": flat(pm25), "pm10": flat(100.0),
                   "nitrogen_dioxide": flat(20.0), "sulphur_dioxide": flat(10.0), "carbon_monoxide": flat(co_ug),
                   "ozone": flat(30.0)},
        "current": {"time": now, "interval": 900, "pm2_5": pm25, "pm10": 100.0, "nitrogen_dioxide": 20.0,
                    "sulphur_dioxide": 10.0, "carbon_monoxide": co_ug, "ozone": 30.0},
    }


class FakeResponse:
    def __init__(self, payload, status=200):
        self._p, self.status_code, self.text = payload, status, json.dumps(payload)

    def json(self):
        return self._p


class FakeSession:
    def __init__(self, payload=None, status=200, fail=False):
        self.payload, self.status, self.fail, self.calls = payload, status, fail, []

    def get(self, url, params=None, **kw):
        import requests
        self.calls.append((url, params))
        if self.fail:
            raise requests.ConnectionError("offline")
        return FakeResponse(self.payload, self.status)


def test_parse_converts_carbon_monoxide_to_mg_per_m3():
    d = live.parse_payload(make_payload(co_ug=1500), "Delhi", 28.6, 77.2)
    assert d.hourly["CO"].iloc[0] == pytest.approx(1.5)
    assert d.current["CO"] == pytest.approx(1.5)
    assert list(d.hourly.columns) == ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    assert d.now == pd.Timestamp("2026-10-30 14:15")


def test_constant_pollution_gives_the_expected_official_aqi():
    """PM2.5 = 60 ug/m3 is exactly the AQI-100 breakpoint; every other pollutant is cleaner."""
    d = live.parse_payload(make_payload(pm25=60.0), "Delhi", 28.6, 77.2)
    s = live.current_status(d)
    assert s["aqi"] == pytest.approx(100.0)
    assert s["dominant"] == "PM2.5" and s["level"] == 1


def test_trailing_window_needs_enough_history():
    d = live.parse_payload(make_payload(), "Delhi", 28.6, 77.2)
    series = live.official_style_aqi(d.hourly)["AQI"]
    assert series.iloc[:10].isna().all()          # < 16 hours of history -> no AQI yet
    assert series.iloc[30:].notna().all()


def test_daily_outlook_has_one_row_per_day_with_valid_aqi():
    d = live.parse_payload(make_payload(), "Delhi", 28.6, 77.2)
    daily = live.daily_outlook(d.hourly)
    assert len(daily) == 5 and daily["AQI"].between(0, 500).all()
    assert (daily["AQI"].round() == 100).all()


def test_cleanest_window_is_in_daytime_and_in_the_future():
    d = live.demo_data("Delhi", 28.6, 77.2)
    w = live.cleanest_window(d.hourly, d.now)
    assert w is not None and w["start"] > d.now
    assert 6 <= w["start"].hour <= 21


def test_provider_error_and_empty_data_become_friendly_errors():
    with pytest.raises(live.LiveDataError):
        live.parse_payload({"error": True, "reason": "bad"}, "x", 0, 0)
    empty = make_payload()
    for k in ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone"]:
        empty["hourly"][k] = [None] * 120
    with pytest.raises(live.LiveDataError):
        live.parse_payload(empty, "x", 0, 0)


def test_fetch_uses_expected_request_and_saves_a_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "CACHE_DIR", tmp_path)
    sess = FakeSession(make_payload())
    d = live.fetch(28.6, 77.2, "Delhi", session=sess)
    url, params = sess.calls[0]
    assert url == live.API_URL and params["past_days"] == 2 and params["forecast_days"] == 3
    assert "pm2_5" in params["hourly"] and params["timezone"] == "auto"
    assert not d.stale and any(tmp_path.glob("*.json"))


def test_fetch_falls_back_to_saved_data_when_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "CACHE_DIR", tmp_path)
    live.fetch(28.6, 77.2, "Delhi", session=FakeSession(make_payload()))
    d = live.fetch(28.6, 77.2, "Delhi", session=FakeSession(fail=True))
    assert d.stale
    with pytest.raises(live.LiveDataError):                      # nothing saved for another place
        live.fetch(10.0, 10.0, "Nowhere", session=FakeSession(fail=True))


def test_http_errors_are_reported_not_raised_raw(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "CACHE_DIR", tmp_path)
    with pytest.raises(live.LiveDataError, match="error 500"):
        live.fetch(1, 1, "x", session=FakeSession({"reason": "boom"}, status=500))


def test_fetch_many_parses_a_list_of_places():
    sess = FakeSession([make_payload(pm25=30), make_payload(pm25=150)])
    out = live.fetch_many([("A", 1, 1), ("B", 2, 2)], session=sess)
    assert [d.place for d in out] == ["A", "B"]
    assert sess.calls[0][1]["latitude"] == "1,2"
    assert live.current_status(out[1])["aqi"] > live.current_status(out[0])["aqi"]


def test_search_places_parses_geocoding_results_and_handles_no_match():
    sess = FakeSession({"results": [{"name": "Noida", "admin1": "Uttar Pradesh", "latitude": 28.5, "longitude": 77.4}]})
    r = live.search_places("Noida", session=sess)
    assert r[0]["label"] == "Noida, Uttar Pradesh" and sess.calls[0][1]["countryCode"] == "IN"
    assert live.search_places("zzzz", session=FakeSession({})) == []
    assert live.search_places("a") == []


def test_demo_data_is_complete_and_flagged():
    d = live.demo_data("Mumbai", 19.0, 72.8)
    assert d.demo and len(d.hourly) == 120 and live.current_status(d)["aqi"] > 0
