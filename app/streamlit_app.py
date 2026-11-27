"""Live air-quality dashboard for everyday people.

Run with:   streamlit run app/streamlit_app.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import pandas as pd
import streamlit as st

import history
import ui
from config import DATA_PATH, MODELS_DIR
from src import live
from src.advice import GROUPS, POLLUTANT_INFO, friendly_name, get_advice
from src.aqi import CATEGORIES, aqi_from_pollutants, category_index, sub_indices
from src.data import clean, load_raw
from src.locations import COMPARE_CITIES, DEFAULT_CITY, INDIAN_CITIES

st.set_page_config(page_title="Is the air safe? | Live AQI India", page_icon="🌫️", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

REFRESH_SECONDS = 15 * 60          # the dashboard re-checks the data source every 15 minutes
CACHE_TTL = 14 * 60                # slightly shorter, so every 15-minute check really downloads fresh data
CHART_CFG = {"displayModeBar": False}
ATTRIBUTION = ("Live air data: <a href='https://open-meteo.com/' target='_blank'>Open-Meteo.com</a>, based on the "
               "Copernicus Atmosphere Monitoring Service (CAMS) ENSEMBLE / global forecasts. History: CPCB records (Kaggle). "
               "Student project. Not an official health advisory.")


# ----------------------------------------------------------------------------- cached loaders
@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_live(lat, lon, place, demo):
    return live.demo_data(place, lat, lon) if demo else live.fetch(lat, lon, place)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_many(names, demo):
    places = [(n, *INDIAN_CITIES[n]) for n in names]
    return live.demo_many(places) if demo else live.fetch_many(places)


@st.cache_data(ttl=3600, show_spinner=False)
def find_places(query):
    try:
        return live.search_places(query), None
    except live.LiveDataError as e:
        return [], str(e)


@st.cache_resource(ttl=300, show_spinner=False)
def get_history_df():
    try:
        return clean(load_raw(DATA_PATH))[0]
    except (FileNotFoundError, ValueError):
        return None


@st.cache_resource(ttl=300, show_spinner="Loading the AI models ...")
def get_forecaster():
    try:
        from src.predict import Forecaster
        return Forecaster(DATA_PATH, MODELS_DIR)
    except (FileNotFoundError, ValueError):
        return None


# ----------------------------------------------------------------------------- sidebar
def sidebar():
    st.sidebar.title("🌫️ Air check")
    demo = st.sidebar.toggle("Demo mode (works without internet)", value=bool(os.environ.get("AQI_DEMO")),
                             help="Shows made-up data so you can try the dashboard offline. Switch it off for real data.")
    mode = st.sidebar.radio("Where?", ["Pick a city", "Search any place"], horizontal=True)
    names = list(INDIAN_CITIES)
    place, (lat, lon) = DEFAULT_CITY, INDIAN_CITIES[DEFAULT_CITY]
    if mode == "Pick a city":
        place = st.sidebar.selectbox("City", names, index=names.index(DEFAULT_CITY))
        lat, lon = INDIAN_CITIES[place]
    else:
        q = st.sidebar.text_input("Type a town or city", placeholder="e.g. Noida, Mysuru, Dehradun")
        if len(q.strip()) >= 2:
            if demo:
                results = [{"label": n, "name": n, "lat": c[0], "lon": c[1]} for n, c in INDIAN_CITIES.items() if q.lower() in n.lower()]
                err = None if results else "No match in demo mode."
            else:
                results, err = find_places(q.strip())
            if results:
                label = st.sidebar.selectbox("Pick the match", [r["label"] for r in results])
                r = next(x for x in results if x["label"] == label)
                place, lat, lon = r["name"], r["lat"], r["lon"]
            else:
                st.sidebar.caption(err or "No place found. Try another spelling.")
    group = st.sidebar.selectbox("Who is this advice for?", list(GROUPS), format_func=GROUPS.get,
                                 help="Children, older adults, pregnant women and people with asthma or heart/lung "
                                      "conditions get the advice for the next worse level, because they feel pollution earlier.")
    if st.sidebar.button("🔄 Refresh now", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.sidebar.caption("The page checks for new data every 15 minutes by itself.")
    return {"place": place, "lat": lat, "lon": lon, "group": group, "demo": demo}


# ----------------------------------------------------------------------------- tab 1: live air
def _trend_text(i, today_aqi, aqi):
    if i == 0:
        return "Average for the whole day"
    diff = aqi - today_aqi
    if diff >= 15:
        return "▲ Worse than today"
    if diff <= -15:
        return "▼ Better than today"
    return "≈ Similar to today"


@st.fragment(run_every=REFRESH_SECONDS)
def live_page(place, lat, lon, group, demo):
    try:
        data = load_live(lat, lon, place, demo)
        status = live.current_status(data)
    except live.LiveDataError as e:
        st.error(f"😕 {e}")
        st.info("Tip: switch on **Demo mode** in the left menu to see how the dashboard looks without internet.")
        return

    adv = get_advice(status["level"], group)
    aqi, level = status["aqi"], status["level"]
    dominant = status["dominant"]
    culprit = friendly_name(dominant) if dominant else "-"

    if data.demo:
        st.warning("🧪 **Demo mode:** these numbers are made up to show how the dashboard works. Switch it off for real data.")
    elif data.stale:
        st.warning(f"📡 Could not reach the live service, so this is the last saved data from {data.fetched_at:%d %b, %I:%M %p}.")

    updated = (f"Checked at {data.fetched_at:%I:%M %p} · re-checks every 15 minutes · "
               f"latest data point: {status['hour']:%a %I %p}")
    tag = "DEMO DATA" if data.demo else ("LAST SAVED DATA" if data.stale else None)
    c1, c2 = st.columns([3, 2], gap="large")
    c1.markdown(ui.hero_html(place, aqi, level, adv["headline"].replace("The air is ", "").capitalize(), adv["go_out"],
                             adv["go_out_icon"], culprit, updated, tag), unsafe_allow_html=True)
    c2.plotly_chart(ui.gauge_fig(aqi, level), key="gauge", width="stretch", config=CHART_CFG)
    st.caption("ⓘ Estimates from an atmospheric model (about 45 km wide grid), not a street-level monitor. "
               "The provider produces new forecasts twice a day, so numbers may not change at every check. "
               "Readings at the monitor nearest you can differ.")

    # ---- quick answers
    window = live.cleanest_window(data.hourly, data.now)
    q1, q2, q3 = st.columns(3)
    note = f"Advice for: {adv['group_label']}" + (" (extra caution applied)" if adv["adjusted"] else "")
    q1.markdown(ui.info_card("Safe to go out?", f"{adv['go_out_icon']} {adv['go_out']}", note, ui.COLORS[level]), unsafe_allow_html=True)
    info = POLLUTANT_INFO.get(dominant, ("", ""))
    q2.markdown(ui.info_card("What is polluting the air most", culprit, info[1], ui.COLORS[level]), unsafe_allow_html=True)
    if window:
        when = f"{window['start']:%a %I %p} to {window['end']:%I %p}"
        extra = "Even then, take care." if window["level"] >= 3 else "Best time for a walk or exercise."
        q3.markdown(ui.info_card("Cleanest time to go out", when, f"Expected AQI about {window['aqi']:.0f}. {extra}",
                                 ui.COLORS[window["level"]]), unsafe_allow_html=True)
    else:
        q3.markdown(ui.info_card("Cleanest time to go out", "Not available", "Not enough forecast data."), unsafe_allow_html=True)

    # ---- next 2 days
    st.markdown("## 📅 The next 2 days")
    daily = live.daily_outlook(data.hourly)
    today = data.now.normalize()
    upcoming = daily[daily["date"] >= today].head(3).reset_index(drop=True)
    if len(upcoming) >= 2:
        titles = ["Today", "Tomorrow", upcoming.loc[2, "date"].strftime("%A") if len(upcoming) > 2 else ""]
        rows = [{"title": titles[i], "date": r["date"], "aqi": r["AQI"], "level": int(r["level"]),
                 "trend": _trend_text(i, upcoming.loc[0, "AQI"], r["AQI"]), "dominant": r["dominant"]}
                for i, r in upcoming.iterrows()]
        tomorrow = rows[1]
        verdict = {"▲": "get worse", "▼": "get better", "≈": "stay about the same"}[rows[1]["trend"][0]]
        st.markdown(f"<div class='note'>Tomorrow the air is expected to <b>{verdict}</b>: "
                    f"<b>{CATEGORIES[tomorrow['level']]}</b> (AQI about {tomorrow['aqi']:.0f}).</div>", unsafe_allow_html=True)
        st.markdown(ui.day_cards_html(rows), unsafe_allow_html=True)
    series = live.official_style_aqi(data.hourly)["AQI"]
    st.markdown("#### Hour by hour")
    st.plotly_chart(ui.outlook_fig(series, data.now), key="outlook", width="stretch", config=CHART_CFG)
    st.caption("Hover over the line to read any hour. Drag to move around. The dotted red line is what we expect. "
               "Coloured bands show the health categories.")

    # ---- what to do
    st.markdown(f"## 🩺 What you should do ({adv['group_label'].lower()})")
    st.markdown(f"<div class='note'><b>{adv['emoji']} {CATEGORIES[level]}:</b> {adv['meaning']}</div>", unsafe_allow_html=True)
    st.markdown(ui.tips_html(adv["cards"]), unsafe_allow_html=True)
    for n in adv["notes"]:
        st.markdown(f"<div class='note'>💡 {n}</div>", unsafe_allow_html=True)
    st.caption("General guidance, not medical advice. If you feel unwell, talk to a doctor.")

    # ---- health scale and pollutants
    st.markdown("## 🌈 How bad is it? The health scale")
    st.markdown(ui.ladder_html(aqi), unsafe_allow_html=True)
    with st.expander("What does AQI mean?"):
        st.write("The Air Quality Index (AQI) turns several pollutants into one easy number from 0 to 500. "
                 "The **higher the number, the worse the air**. India's official scale (CPCB) takes the **worst single pollutant** "
                 "as the AQI, so one bad pollutant is enough to make the air unhealthy.")
        for i, c in enumerate(CATEGORIES):
            st.markdown(f"{ui.pill(i)} &nbsp; {ui.RANGES[i]} &nbsp;-&nbsp; {ui.MEANING[i]}", unsafe_allow_html=True)

    st.markdown("## 🔬 What is in the air right now?")
    left, right = st.columns([3, 2], gap="large")
    left.plotly_chart(ui.pollutant_fig(status["sub_indices"], data.current, dominant), key="pollutants",
                      width="stretch", config=CHART_CFG)
    left.caption("Each bar is a pollution score: the longest bar (⭐) decides the AQI.")
    lines = "".join(
        f"<div style='margin:6px 0'><b>{friendly_name(p)}</b> ({p}): {data.current[p]:.1f} {ui.UNITS[p]}"
        f"<br><span style='color:#6b7280;font-size:.88rem'>{POLLUTANT_INFO[p][1]}</span></div>"
        for p in POLLUTANT_INFO if p in data.current)
    right.markdown(f"<div class='card'><div class='label'>Measured concentrations</div>{lines}</div>", unsafe_allow_html=True)

    # ---- context from history (only if the CPCB file is present)
    hist = get_history_df()
    if hist is not None and place in set(hist["City"]):
        typ = history.typical_for_month(hist, place, data.now.month)
        if typ:
            comp = "higher than" if aqi > typ["p75"] else ("lower than" if aqi < typ["p25"] else "within the usual range of")
            st.markdown(f"<div class='note'>📚 <b>Compared with past years:</b> a typical {data.now:%B} day in {place} has an AQI of "
                        f"about {typ['median']:.0f} (usually {typ['p25']:.0f} to {typ['p75']:.0f}). Right now it is "
                        f"<b>{comp}</b> that.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='footer'>{ATTRIBUTION}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- tab 2: compare cities
@st.fragment(run_every=REFRESH_SECONDS)
def compare_page(demo):
    st.markdown("### Which Indian city has the worst air right now?")
    try:
        items = load_many(tuple(COMPARE_CITIES), demo)
    except live.LiveDataError as e:
        st.error(f"😕 {e}")
        st.info("Tip: switch on **Demo mode** in the left menu.")
        return
    rows = []
    for d in items:
        try:
            s = live.current_status(d)
        except live.LiveDataError:
            continue
        rows.append({"city": d.place, "aqi": s["aqi"], "level": s["level"], "main pollutant": friendly_name(s["dominant"]),
                     "lat": d.lat, "lon": d.lon, "color": ui.COLORS[s["level"]], "size": 45000})
    if not rows:
        st.warning("No data available right now.")
        return
    df = pd.DataFrame(rows).sort_values("aqi", ascending=False).reset_index(drop=True)
    if items[0].demo:
        st.warning("🧪 Demo mode: made-up numbers.")
    worst, best = df.iloc[0], df.iloc[-1]
    a, b = st.columns(2)
    a.markdown(ui.info_card("Most polluted", f"{worst['city']} · {worst['aqi']:.0f}", f"{CATEGORIES[worst['level']]} · mainly {worst['main pollutant'].lower()}",
                            ui.COLORS[worst["level"]]), unsafe_allow_html=True)
    b.markdown(ui.info_card("Cleanest", f"{best['city']} · {best['aqi']:.0f}", f"{CATEGORIES[best['level']]}", ui.COLORS[best["level"]]),
               unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2], gap="large")
    c1.plotly_chart(ui.cities_fig(df), key="cities", width="stretch", config=CHART_CFG)
    c2.map(df, latitude="lat", longitude="lon", color="color", size="size", zoom=3.4, height=470)
    st.caption("Dots on the map are coloured by health category. Hover over a bar for details. "
               "Model estimates, so they can differ from local monitors.")
    st.markdown(f"<div class='footer'>{ATTRIBUTION}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- tab 3: try it yourself
PRESETS = {
    "😊 Clean day": {"PM2.5": 20, "PM10": 40, "NO2": 15, "SO2": 5, "CO": 0.4, "O3": 40},
    "🚗 Busy city day": {"PM2.5": 85, "PM10": 170, "NO2": 50, "SO2": 15, "CO": 1.2, "O3": 40},
    "🌫️ Winter smog day": {"PM2.5": 260, "PM10": 430, "NO2": 120, "SO2": 30, "CO": 3.5, "O3": 25},
}


def _set_preset(vals):
    for k, v in vals.items():
        st.session_state[f"wi_{k}"] = v


def try_page(place, group):
    st.markdown("### Try it yourself: how bad would the air be?")
    st.write("Move the sliders to see how each pollutant changes the AQI, or start with an example.")
    for k, v in PRESETS["🚗 Busy city day"].items():
        st.session_state.setdefault(f"wi_{k}", v)
    cols = st.columns(len(PRESETS))
    for col, (name, vals) in zip(cols, PRESETS.items()):
        col.button(name, on_click=_set_preset, args=(vals,), width="stretch")
    s1, s2, s3 = st.columns(3)
    conc = {
        "PM2.5": s1.slider("Fine dust (PM2.5), µg/m³", 0, 500, key="wi_PM2.5"),
        "PM10": s1.slider("Coarse dust (PM10), µg/m³", 0, 800, key="wi_PM10"),
        "NO2": s2.slider("Vehicle fumes (NO₂), µg/m³", 0, 300, key="wi_NO2"),
        "SO2": s2.slider("Industrial gas (SO₂), µg/m³", 0, 200, key="wi_SO2"),
        "CO": s3.slider("Carbon monoxide (CO), mg/m³", 0.0, 20.0, step=0.1, key="wi_CO"),
        "O3": s3.slider("Ozone (O₃), µg/m³", 0, 300, key="wi_O3"),
    }
    frame = pd.DataFrame([conc])
    aqi_s, dom_s = aqi_from_pollutants(frame)
    aqi, dominant = float(aqi_s.iloc[0]), dom_s.iloc[0]
    level = int(category_index([aqi])[0])
    adv = get_advice(level, group)
    c1, c2 = st.columns([3, 2], gap="large")
    c1.markdown(ui.hero_html("Your scenario", aqi, level, adv["headline"].replace("The air is ", "").capitalize(), adv["go_out"],
                             adv["go_out_icon"], friendly_name(dominant), "Calculated with India's official (CPCB) method"),
                unsafe_allow_html=True)
    c2.plotly_chart(ui.gauge_fig(aqi, level), key="wi_gauge", width="stretch", config=CHART_CFG)
    sub = {c.replace("SI_", ""): v for c, v in sub_indices(frame).iloc[0].items() if pd.notna(v)}
    st.plotly_chart(ui.pollutant_fig(sub, conc, dominant), key="wi_poll", width="stretch", config=CHART_CFG)
    st.markdown(f"<div class='note'>{adv['meaning']} {adv['go_out_icon']} <b>{adv['go_out']}</b></div>", unsafe_allow_html=True)
    fc = get_forecaster()
    if fc is not None and place in fc.cities:
        est = fc.nowcast(place, pd.Timestamp.now().month, conc)
        st.caption(f"For comparison, our trained AI (learned from 2015-2020 records in {place}) would estimate AQI "
                   f"{est['ml_estimate']:.0f} ({est['ml_category']}) for these readings.")


# ----------------------------------------------------------------------------- tab 5: about
def about_page():
    st.markdown("### About this dashboard")
    st.markdown("""
**What it does.** Shows how clean or polluted the air is **right now** in Indian cities, what to expect over the **next 2 days**, and what to do about it for your health.

**Where the live numbers come from.** [Open-Meteo](https://open-meteo.com/), which provides atmospheric-model data from the Copernicus Atmosphere Monitoring Service (CAMS). We turn the pollutant levels into an Indian AQI using the **official CPCB method** (worst pollutant wins; 24-hour averages for dust and most gases, 8-hour for CO and ozone).

**Things worth knowing**
- These are **model estimates** for an area of roughly 45 km, not readings from the monitor on your street. Local values can differ, especially near traffic, factories or construction.
- The data provider refreshes its forecasts about twice a day. This page checks for new data **every 15 minutes**, but the numbers only change when the provider publishes something new.
- Forecasts get less certain the further ahead you look.
- This is a student project and **not an official health advisory**. Health tips are general guidance, not medical advice.

**The AI part (see the "History and our AI" tab).** We trained machine-learning models on 5 years of official CPCB records for 26 cities. They learn seasonal patterns and how pollution builds up over days, and are tested on years they never saw. The scorecard shows how often they would have warned about bad-air days.

**Credits.** Live data: Open-Meteo.com / CAMS. Historical records: CPCB (via Kaggle, *Air Quality Data in India 2015-2020*).
""")


# ----------------------------------------------------------------------------- main
def main():
    ctx = sidebar()
    st.markdown("# 🌫️ Is the air safe to breathe today?")
    st.markdown("Live air quality for Indian cities, a 2-day outlook and simple advice to protect your health.")
    t1, t2, t3, t4, t5 = st.tabs(["🌫️ Air now and next 2 days", "🗺️ Compare cities", "🧪 Try it yourself",
                                  "📊 History and our AI", "ℹ️ About"])
    with t1:
        live_page(ctx["place"], ctx["lat"], ctx["lon"], ctx["group"], ctx["demo"])
    with t2:
        compare_page(ctx["demo"])
    with t3:
        try_page(ctx["place"], ctx["group"])
    with t4:
        history.render(get_history_df(), get_forecaster())
    with t5:
        about_page()


main()
