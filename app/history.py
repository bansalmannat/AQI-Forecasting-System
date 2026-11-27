"""'History and our AI' tab: seasonal patterns, honest back-tests and an accuracy scorecard."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import ui
from config import REPORTS_DIR
from src.aqi import category_of

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def typical_for_month(clean_df: pd.DataFrame, city: str, month: int):
    """Typical AQI for a city in a calendar month, from the 2015-2020 CPCB records (None if too little data)."""
    g = clean_df[(clean_df["City"] == city) & (clean_df["Date"].dt.month == month)]["AQI"].dropna()
    if len(g) < 20:
        return None
    return {"median": float(g.median()), "p25": float(g.quantile(0.25)), "p75": float(g.quantile(0.75)), "days": int(len(g))}


def _seasons(clean_df):
    d = clean_df.dropna(subset=["AQI"]).copy()
    d["month"] = d["Date"].dt.month
    return d.pivot_table(index="City", columns="month", values="AQI", aggfunc="mean")


def view_patterns(clean_df: pd.DataFrame):
    st.subheader("Which months are the worst?")
    pivot = _seasons(clean_df)
    pivot.columns = [MONTHS[m - 1] for m in pivot.columns]
    st.plotly_chart(ui.heatmap_fig(pivot), width="stretch", config={"displayModeBar": False})
    st.caption("Average AQI by city and month, from 2015-2020 government (CPCB) records. Hover over a square for details.")
    city = st.selectbox("See one city", list(pivot.index), index=list(pivot.index).index("Delhi") if "Delhi" in pivot.index else 0,
                        key="hist_city")
    row = pivot.loc[city].dropna()
    worst, best = row.idxmax(), row.idxmin()
    st.markdown(f"<div class='note'>In <b>{city}</b> the air is usually worst in <b>{worst}</b> "
                f"(average AQI {row.max():.0f}, {category_of(row.max())}) and best in <b>{best}</b> "
                f"(average AQI {row.min():.0f}, {category_of(row.min())}).</div>", unsafe_allow_html=True)


def view_backtest(fc):
    st.subheader("Can our AI really see 3 days ahead? Test it on the past")
    if fc is None:
        st.info("Train the models first (`python -m src.train`) to unlock this test.")
        return
    st.write("Pick a day in 2019-2020. The AI only gets to see the data up to that day, forecasts the next 3 days, "
             "and you can compare with what actually happened. The AI was **not trained** on these dates.")
    c1, c2 = st.columns(2)
    city = c1.selectbox("City", fc.cities, index=fc.cities.index("Delhi") if "Delhi" in fc.cities else 0, key="bt_city")
    dates = fc.available_dates(city)
    dates = dates[dates > fc.train_end]
    if dates.empty:
        st.warning("No test-period data for this city.")
        return
    as_of = c2.date_input("Forecast made at the end of", value=dates.iloc[len(dates) // 2].date(),
                          min_value=dates.min().date(), max_value=dates.max().date(), key="bt_date")
    fdf = fc.forecast(city, as_of, holdout=True)
    base = fdf.attrs["base_date"]
    st.plotly_chart(ui.backtest_fig(fc.history(city, base, 45), fdf), width="stretch", config={"displayModeBar": False})
    show = fdf[["date", "forecast_aqi", "low", "high", "category", "actual_aqi"]].copy()
    show["date"] = show["date"].dt.strftime("%a %d %b")
    show.attrs = {}
    show.columns = ["Day", "AI forecast", "Likely low", "Likely high", "Health category", "What actually happened"]
    st.dataframe(show.round(0), hide_index=True, width="stretch")


def view_scorecard(fc):
    st.subheader("How accurate is our AI?")
    lb_path = REPORTS_DIR / "leaderboard.csv"
    if fc is None or not lb_path.exists():
        st.info("Run `python -m src.train` first. The scorecard appears here after training.")
        return
    lb = pd.read_csv(lb_path)
    h1 = lb[lb["task"] == "forecast_h1"]
    best = h1[h1["chosen"]].iloc[0]
    naive = h1[h1["model"] == "Persistence"].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.markdown(ui.info_card("Typical next-day error", f"±{best['MAE']:.0f} AQI points",
                             f"A simple 'tomorrow = today' guess is off by ±{naive['MAE']:.0f}."), unsafe_allow_html=True)
    c2.markdown(ui.info_card("Bad-air days warned", f"{best['alert_recall'] * 100:.0f}%",
                             "Share of 'Poor or worse' days the AI warned about the day before."), unsafe_allow_html=True)
    c3.markdown(ui.info_card("Right health category", f"{best['category_accuracy'] * 100:.0f}%",
                             f"{best['within_one_category'] * 100:.0f}% were within one category."), unsafe_allow_html=True)
    st.caption(f"Scores are from 2019-2020, years the AI never saw while learning. Best model: {best['model']}.")
    with st.expander("Details for evaluators"):
        task = st.selectbox("Task", lb["task"].unique(), index=1 if lb["task"].nunique() > 1 else 0, key="sc_task")
        cols = ["model", "type", "cv_MAE", "MAE", "RMSE", "R2", "category_accuracy", "within_one_category", "alert_recall", "chosen"]
        st.dataframe(lb[lb["task"] == task][cols].round(3), hide_index=True, width="stretch")
        figs = REPORTS_DIR / "figures"
        for pair in [("model_comparison.png", "pred_vs_actual_h1.png"), ("confusion_h1.png", "importance_h1.png"),
                     ("timeseries_h1.png", "city_error_h1.png")]:
            cols2 = st.columns(2)
            for col, name in zip(cols2, pair):
                if (figs / name).exists():
                    col.image(str(figs / name), width="stretch")
        m_path = REPORTS_DIR / "metrics.json"
        if m_path.exists():
            st.json(json.loads(m_path.read_text())["data_quality"], expanded=False)


def render(clean_df, fc):
    if clean_df is None:
        st.info("This tab uses the 2015-2020 government records. Put `city_day.csv` in the `data` folder to unlock it.")
        return
    view = st.radio("Show me", ["Worst months", "Test the AI on past days", "AI scorecard"], horizontal=True, key="hist_view")
    {"Worst months": lambda: view_patterns(clean_df), "Test the AI on past days": lambda: view_backtest(fc),
     "AI scorecard": lambda: view_scorecard(fc)}[view]()
