"""Live air-quality data and the CPCB-style calculations on top of it.

Data source: Open-Meteo Air Quality API (free, no key) = Copernicus CAMS atmospheric model.
IMPORTANT, and shown to users in the dashboard:
* these are model ESTIMATES for a grid cell of roughly 45 km, not readings from a street-level monitor;
* the provider produces new model runs about twice a day and interpolates hourly values;
  the dashboard still checks for new data every 15 minutes.

How the numbers are turned into an Indian AQI (CPCB method):
* PM2.5, PM10, NO2, SO2 -> average of the last 24 hours (needs >= 16 hours of data)
* CO, O3                -> average of the last 8 hours (needs >= 6 hours)
* AQI = the highest ("worst") pollutant sub-index
"""
from __future__ import annotations

import json
import os
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROOT
from src.aqi import aqi_from_pollutants, category_index, sub_indices

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
CACHE_DIR = Path(os.environ.get("AQI_CACHE_DIR", ROOT / "data" / ".live_cache"))
SOURCE_NAME = "Open-Meteo / Copernicus CAMS"
MAX_CACHE_AGE_HOURS = 36

API_VARS = {"pm2_5": "PM2.5", "pm10": "PM10", "nitrogen_dioxide": "NO2",
            "sulphur_dioxide": "SO2", "carbon_monoxide": "CO", "ozone": "O3"}
TRAILING_WINDOWS = {"PM2.5": (24, 16), "PM10": (24, 16), "NO2": (24, 16), "SO2": (24, 16), "CO": (8, 6), "O3": (8, 6)}


class LiveDataError(RuntimeError):
    """Raised with a message that is safe to show to the user."""


@dataclass
class LiveData:
    place: str
    lat: float
    lon: float
    hourly: pd.DataFrame          # index = local time (naive); PM2.5, PM10, NO2, SO2, O3 in ug/m3, CO in mg/m3
    now: pd.Timestamp             # local time of the latest model step
    current: dict                 # latest concentrations (same units as above)
    fetched_at: datetime          # when WE downloaded the data (this computer's clock)
    source: str = SOURCE_NAME
    stale: bool = False           # True = network failed, showing the last saved download
    demo: bool = False


# ----------------------------------------------------------------------------- parsing
def parse_payload(p: dict, place: str, lat: float, lon: float, fetched_at: datetime | None = None,
                  demo: bool = False) -> LiveData:
    """Turn one Open-Meteo JSON object into a LiveData.  Pure function: easy to test offline."""
    if not isinstance(p, dict) or p.get("error"):
        raise LiveDataError(f"The air-quality service reported a problem: {p.get('reason', 'unknown') if isinstance(p, dict) else 'bad reply'}")
    h = p.get("hourly") or {}
    if "time" not in h:
        raise LiveDataError("The air-quality service returned no hourly data for this place.")
    df = pd.DataFrame({API_VARS[k]: pd.to_numeric(pd.Series(h[k]), errors="coerce") for k in API_VARS if k in h})
    df.index = pd.to_datetime(h["time"])
    df.index.name = "Time"
    if "CO" in df:
        df["CO"] = df["CO"] / 1000.0               # API gives ug/m3; CPCB uses mg/m3
    if df.dropna(how="all").empty:
        raise LiveDataError("No air-quality values are available for this place right now.")

    cur = p.get("current") or {}
    current = {API_VARS[k]: float(v) for k, v in cur.items() if k in API_VARS and v is not None}
    if "CO" in current:
        current["CO"] = current["CO"] / 1000.0
    if cur.get("time"):
        now = pd.Timestamp(cur["time"])
    else:
        offset = timedelta(seconds=int(p.get("utc_offset_seconds", 0)))
        now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None) + offset)
    earlier = df.index[df.index <= now.floor("h")]
    if len(earlier) == 0:
        raise LiveDataError("The air-quality data does not cover the current time.")
    now_hour = earlier.max()
    if not current:
        current = {c: float(df.loc[now_hour, c]) for c in df.columns if pd.notna(df.loc[now_hour, c])}
    return LiveData(place=place, lat=float(lat), lon=float(lon), hourly=df, now=now, current=current,
                    fetched_at=fetched_at or datetime.now(), demo=demo)


# ----------------------------------------------------------------------------- network
def _get_json(url, params, session=None, timeout=15):
    import requests
    getter = session.get if session is not None else requests.get
    try:
        r = getter(url, params=params, timeout=timeout, headers={"User-Agent": "AQI-Student-Dashboard/1.0"})
    except requests.RequestException as e:
        raise LiveDataError("Could not reach the live air-quality service. Please check your internet connection.") from e
    if r.status_code != 200:
        try:
            reason = r.json().get("reason", "")
        except ValueError:
            reason = r.text[:120]
        raise LiveDataError(f"The air-quality service is not available right now (error {r.status_code}). {reason}".strip())
    try:
        return r.json()
    except ValueError as e:
        raise LiveDataError("The air-quality service sent an unreadable reply.") from e


def _params(lat, lon):
    names = ",".join(API_VARS)
    return {"latitude": lat, "longitude": lon, "hourly": names, "current": names,
            "past_days": 2, "forecast_days": 3, "timezone": "auto"}


def _cache_file(lat, lon) -> Path:
    return CACHE_DIR / f"{float(lat):.2f}_{float(lon):.2f}.json"


def _save_cache(lat, lon, payload, fetched_at):
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_file(lat, lon).write_text(json.dumps({"fetched_at": fetched_at.isoformat(), "payload": payload}))
    except OSError:
        pass                                          # caching is a convenience, never fatal


def _load_cache(lat, lon, place):
    try:
        saved = json.loads(_cache_file(lat, lon).read_text())
        fetched = datetime.fromisoformat(saved["fetched_at"])
        if datetime.now() - fetched > timedelta(hours=MAX_CACHE_AGE_HOURS):
            return None
        data = parse_payload(saved["payload"], place, lat, lon, fetched_at=fetched)
        data.stale = True
        return data
    except (OSError, ValueError, KeyError, LiveDataError):
        return None


def fetch(lat: float, lon: float, place: str, session=None) -> LiveData:
    """Download live data for one place.  If the network fails, fall back to the last saved copy."""
    try:
        payload = _get_json(API_URL, _params(lat, lon), session)
        data = parse_payload(payload, place, lat, lon)
        _save_cache(lat, lon, payload, data.fetched_at)
        return data
    except LiveDataError:
        cached = _load_cache(lat, lon, place)
        if cached is not None:
            return cached
        raise


def fetch_many(places: list, session=None) -> list:
    """places = [(name, lat, lon), ...] -> list of LiveData, in a single API call."""
    params = _params(",".join(str(p[1]) for p in places), ",".join(str(p[2]) for p in places))
    payload = _get_json(API_URL, params, session)
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(places):
        raise LiveDataError("The air-quality service returned an unexpected number of places.")
    out = []
    for (name, lat, lon), item in zip(places, items):
        try:
            out.append(parse_payload(item, name, lat, lon))
        except LiveDataError:
            continue
    if not out:
        raise LiveDataError("No air-quality values are available right now.")
    return out


def search_places(query: str, country_code: str = "IN", count: int = 6, session=None) -> list:
    """Find places by name (any town or city).  Returns [] if nothing matches."""
    query = (query or "").strip()
    if len(query) < 2:
        return []
    payload = _get_json(GEOCODE_URL, {"name": query, "count": count, "language": "en", "format": "json",
                                      "countryCode": country_code}, session)
    out = []
    for r in payload.get("results") or []:
        label = ", ".join(x for x in [r.get("name"), r.get("admin1")] if x)
        out.append({"label": label, "name": r.get("name", label), "lat": r["latitude"], "lon": r["longitude"]})
    return out


# ----------------------------------------------------------------------------- calculations
def official_style_aqi(hourly: pd.DataFrame) -> pd.DataFrame:
    """AQI at every hour using CPCB averaging windows (24 h / 8 h).  Columns: AQI, dominant, SI_*."""
    avg = pd.DataFrame(index=hourly.index)
    for pollutant, (window, min_hours) in TRAILING_WINDOWS.items():
        if pollutant in hourly:
            avg[pollutant] = hourly[pollutant].rolling(window, min_periods=min_hours).mean()
    aqi, dominant = aqi_from_pollutants(avg)
    out = sub_indices(avg)
    out["AQI"], out["dominant"] = aqi, dominant
    return out


def instant_aqi(hourly: pd.DataFrame) -> pd.Series:
    """Quick-reacting AQI from each hour's own concentrations (used only to find the cleanest hours of the day)."""
    return aqi_from_pollutants(hourly)[0]


def daily_outlook(hourly: pd.DataFrame) -> pd.DataFrame:
    """One AQI per calendar day: 24 h mean for PM/NO2/SO2, highest 8 h mean for CO/O3 (CPCB daily method)."""
    roll8 = {p: hourly[p].rolling(8, min_periods=6).mean() for p in ("CO", "O3") if p in hourly}
    rows = []
    for day, g in hourly.groupby(hourly.index.normalize()):
        conc = {}
        for p in ("PM2.5", "PM10", "NO2", "SO2"):
            if p in g and g[p].notna().sum() >= 16:
                conc[p] = float(g[p].mean())
        for p, series in roll8.items():
            v = series.reindex(g.index).max()
            if pd.notna(v):
                conc[p] = float(v)
        if not conc:
            continue
        aqi, dom = aqi_from_pollutants(pd.DataFrame([conc]))
        rows.append({"date": day, "AQI": aqi.iloc[0], "dominant": dom.iloc[0], **conc})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["level"] = category_index(out["AQI"].fillna(0))
    return out


def current_status(data: LiveData) -> dict:
    """The headline numbers for 'right now'."""
    series = official_style_aqi(data.hourly)
    hour = series.index[series.index <= data.now.floor("h")].max()
    row = series.loc[hour]
    if pd.isna(row["AQI"]):
        raise LiveDataError("Not enough recent data to work out the AQI for this place.")
    sub = {c.replace("SI_", ""): row[c] for c in series.columns if c.startswith("SI_") and pd.notna(row[c])}
    return {"aqi": float(row["AQI"]), "level": int(category_index([row["AQI"]])[0]), "dominant": row["dominant"],
            "sub_indices": sub, "hour": hour}


def cleanest_window(hourly: pd.DataFrame, now: pd.Timestamp, hours: int = 3, lookahead: int = 30,
                    first_hour: int = 6, last_hour: int = 21):
    """Best `hours`-long daytime slot in the next `lookahead` hours (lowest average AQI)."""
    inst = instant_aqi(hourly)
    window = inst[(inst.index > now) & (inst.index <= now + pd.Timedelta(hours=lookahead))].dropna()
    window = window[(window.index.hour >= first_hour) & (window.index.hour <= last_hour)]
    if len(window) < hours:
        return None
    best = None
    for start in window.index:
        end = start + pd.Timedelta(hours=hours - 1)
        part = window.reindex(pd.date_range(start, end, freq="h"))
        if part.notna().all() and (best is None or part.mean() < best[2]):
            best = (start, end + pd.Timedelta(hours=1), float(part.mean()))
    if best is None:
        return None
    return {"start": best[0], "end": best[1], "aqi": best[2], "level": int(category_index([best[2]])[0])}


# ----------------------------------------------------------------------------- demo data (offline / viva safety net)
def demo_payload(place: str, lat: float, lon: float, base: float | None = None) -> dict:
    """Open-Meteo-shaped fake data, so the whole app can be shown without internet.  Clearly labelled DEMO in the UI."""
    rng = np.random.default_rng(zlib.crc32(place.encode()))
    now = pd.Timestamp.now().floor("h")
    idx = pd.date_range(now.normalize() - pd.Timedelta(days=2), periods=24 * 5, freq="h")
    month = now.month
    winter = 1.0 + 0.9 * np.cos(2 * np.pi * (month - 1) / 12) if month in (10, 11, 12, 1, 2) else 0.6
    level = base if base is not None else (60 + 140 * (lat > 24) * rng.uniform(0.5, 1.0)) * winter
    days = np.repeat(np.clip(1 + np.cumsum(rng.normal(0, 0.18, 5)), 0.4, 2.0), 24)
    hour = idx.hour.to_numpy()
    diurnal = 1 + 0.35 * np.cos(2 * np.pi * (hour - 8) / 24) + 0.15 * np.cos(4 * np.pi * (hour - 20) / 24)
    pm25 = np.clip(level * days * diurnal * rng.lognormal(0, 0.05, len(idx)), 3, 700)
    o3 = np.clip(35 + 45 * np.cos(2 * np.pi * (hour - 15) / 24) + rng.normal(0, 4, len(idx)), 5, None)
    cols = {"pm2_5": pm25, "pm10": pm25 * 1.8, "nitrogen_dioxide": 18 + 0.25 * pm25, "sulphur_dioxide": 8 + 0.08 * pm25,
            "carbon_monoxide": 250 + 5.5 * pm25, "ozone": o3}                     # CO in ug/m3, like the real API
    hourly = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in idx]}
    hourly.update({k: [round(float(x), 1) for x in v] for k, v in cols.items()})
    i_now = int(np.flatnonzero(idx == now)[0])
    current = {"time": now.strftime("%Y-%m-%dT%H:%M"), "interval": 900,
               **{k: round(float(v[i_now]), 1) for k, v in cols.items()}}
    return {"latitude": lat, "longitude": lon, "utc_offset_seconds": 19800, "timezone": "Asia/Kolkata",
            "hourly": hourly, "current": current}


def demo_data(place: str, lat: float, lon: float) -> LiveData:
    return parse_payload(demo_payload(place, lat, lon), place, lat, lon, demo=True)


def demo_many(places: list) -> list:
    return [demo_data(n, la, lo) for n, la, lo in places]
