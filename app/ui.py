"""Visual building blocks: styled HTML cards and interactive Plotly charts."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.advice import EMOJI, GO_OUT, GO_OUT_ICON, MEANING, friendly_name
from src.aqi import CATEGORIES, CATEGORY_COLORS, category_index

EDGES = [0, 50, 100, 200, 300, 400, 500]
COLORS = [CATEGORY_COLORS[c] for c in CATEGORIES]
RANGES = ["0-50", "51-100", "101-200", "201-300", "301-400", "401-500"]
LIGHT_BG = {1, 2}                      # light green / yellow need dark text
UNITS = {"PM2.5": "µg/m³", "PM10": "µg/m³", "NO2": "µg/m³", "SO2": "µg/m³", "O3": "µg/m³", "CO": "mg/m³"}
INK = "#1F2937"

CSS = """
<style>
.block-container {padding-top: 1.4rem; max-width: 1180px;}
.hero {border-radius: 26px; padding: 26px 32px; box-shadow: 0 10px 28px rgba(20,30,60,.18); height: 100%;}
.hero .place {font-size: 1.05rem; opacity: .92; font-weight: 600; letter-spacing: .2px;}
.hero .aqi {font-size: 5.6rem; font-weight: 800; line-height: 1; margin: 4px 0 2px 0;}
.hero .cat {font-size: 1.7rem; font-weight: 700;}
.hero .sub {font-size: 1rem; opacity: .92; margin-top: 8px;}
.hero .chip {display:inline-block; padding: 4px 12px; border-radius: 999px; background: rgba(255,255,255,.22);
             font-weight: 600; font-size: .85rem; margin-top: 12px;}
.card {background:#fff; color:#1F2937; border:1px solid #e6eaf2; border-radius:18px; padding:16px 18px;
       box-shadow: 0 2px 10px rgba(20,30,60,.06); height:100%;}
.card .label {font-size:.82rem; color:#6b7280; font-weight:600; text-transform:uppercase; letter-spacing:.4px;}
.card .big {font-size:1.55rem; font-weight:750; margin-top:4px; line-height:1.2;}
.card .small {font-size:.9rem; color:#4b5563; margin-top:4px;}
.daycard {background:#fff; color:#1F2937; border-radius:20px; padding:16px 18px; border:1px solid #e6eaf2;
          box-shadow: 0 2px 10px rgba(20,30,60,.06); height:100%;}
.daycard .d {font-weight:700; font-size:1.02rem;}
.daycard .n {font-size:2.7rem; font-weight:800; line-height:1.1;}
.daycard .t {font-weight:700;}
.daycard .m {font-size:.88rem; color:#4b5563; margin-top:4px;}
.tip {background:#fff; color:#1F2937; border:1px solid #e6eaf2; border-radius:16px; padding:14px 16px; height:100%;
      box-shadow: 0 2px 8px rgba(20,30,60,.05);}
.tip .ic {font-size:1.6rem;} .tip .tt {font-weight:700; margin:2px 0 4px 0;} .tip .tx {font-size:.93rem; color:#374151;}
.ladder {display:flex; gap:3px; margin-top:26px; position:relative;}
.ladder .seg {flex:1; text-align:center; padding:9px 2px; font-size:.78rem; font-weight:700; border-radius:8px;}
.ladder .marker {position:absolute; top:-24px; transform:translateX(-50%); font-size:1.4rem; line-height:1;}
.note {border-left: 5px solid #1F3A70; background:#f3f6fb; color:#1F2937; border-radius:10px; padding:12px 16px; margin:6px 0;}
.pill {display:inline-block; padding:3px 12px; border-radius:999px; font-weight:700; font-size:.88rem;}
.footer {color:#6b7280; font-size:.82rem; margin-top:28px; border-top:1px solid #e6eaf2; padding-top:10px;}
</style>
"""


def _shade(hex_color: str, factor: float) -> str:
    c = hex_color.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(int(max(0, min(255, v * factor))) for v in (r, g, b)))


def fg_for(level: int) -> str:
    return "#1b1b1b" if level in LIGHT_BG else "#ffffff"


def pill(level: int, text: str | None = None) -> str:
    return (f"<span class='pill' style='background:{COLORS[level]};color:{fg_for(level)}'>"
            f"{text or CATEGORIES[level]}</span>")


# ----------------------------------------------------------------------------- hero + gauge
def hero_html(place, aqi, level, headline, go_out, go_out_icon, culprit, updated, tag=None) -> str:
    c1, c2, fg = COLORS[level], _shade(COLORS[level], 0.72), fg_for(level)
    tag_html = f"<div class='chip'>{tag}</div>" if tag else ""
    return f"""
<div class='hero' style='background: linear-gradient(135deg, {c1} 0%, {c2} 100%); color:{fg}'>
  <div class='place'>📍 {place} &nbsp;·&nbsp; Air quality right now</div>
  <div class='aqi'>{aqi:.0f}</div>
  <div class='cat'>{EMOJI[level]} {CATEGORIES[level]} &nbsp;-&nbsp; {headline}</div>
  <div class='sub'>{go_out_icon} <b>Safe to go out?</b> {go_out}</div>
  <div class='sub'>Main pollutant: <b>{culprit}</b></div>
  <div class='sub' style='font-size:.88rem'>{updated}</div>
  {tag_html}
</div>"""


def gauge_fig(aqi: float, level: int) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=float(aqi),
        number={"font": {"size": 46, "color": INK}, "valueformat": ".0f"},
        gauge={"axis": {"range": [0, 500], "tickvals": EDGES, "tickfont": {"size": 11}},
               "bar": {"color": "#1f2937", "thickness": 0.22},
               "steps": [{"range": [lo, hi], "color": COLORS[i]} for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:]))],
               "threshold": {"line": {"color": "#111", "width": 5}, "thickness": 0.85, "value": float(aqi)}}))
    fig.update_layout(height=280, margin=dict(l=18, r=18, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font={"family": "sans-serif"})
    return fig


# ----------------------------------------------------------------------------- cards
def info_card(label: str, big: str, small: str = "", accent: str | None = None) -> str:
    style = f"border-top:6px solid {accent};" if accent else ""
    return (f"<div class='card' style='{style}'><div class='label'>{label}</div>"
            f"<div class='big'>{big}</div><div class='small'>{small}</div></div>")


def day_cards_html(rows: list) -> str:
    """rows: [{'title','date','aqi','level','trend','dominant'}]"""
    cards = []
    for r in rows:
        lvl = r["level"]
        cards.append(f"""
<div class='daycard' style='border-top:8px solid {COLORS[lvl]}'>
  <div class='d'>{r['title']} <span style='color:#6b7280;font-weight:500'>· {r['date']:%a %d %b}</span></div>
  <div class='n'>{r['aqi']:.0f} <span style='font-size:1.6rem'>{EMOJI[lvl]}</span></div>
  <div class='t'>{pill(lvl)}</div>
  <div class='m'>{r['trend']}</div>
  <div class='m'>{MEANING[lvl]}</div>
</div>""")
    return "<div style='display:grid;grid-template-columns:repeat(%d,1fr);gap:14px'>%s</div>" % (len(cards), "".join(cards))


def tips_html(cards: list) -> str:
    items = "".join(
        f"<div class='tip'><div class='ic'>{ic}</div><div class='tt'>{title}</div><div class='tx'>{txt}</div></div>"
        for ic, title, txt in cards)
    return f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px'>{items}</div>"


def ladder_html(aqi: float) -> str:
    level = int(category_index([aqi])[0])
    lo, hi = EDGES[level], EDGES[level + 1]
    frac = 1.0 if aqi >= 500 else max(0.0, min(1.0, (aqi - lo) / (hi - lo)))
    pos = (level + frac) / 6 * 100
    segs = "".join(
        f"<div class='seg' style='background:{COLORS[i]};color:{fg_for(i)};"
        f"{'outline:3px solid #111;' if i == level else 'opacity:.9;'}'>{CATEGORIES[i]}<br>"
        f"<span style='font-weight:500'>{RANGES[i]}</span></div>" for i in range(6))
    return f"<div class='ladder'><div class='marker' style='left:{pos:.1f}%'>🔻</div>{segs}</div>"


# ----------------------------------------------------------------------------- charts
def _bands(fig, ymax):
    for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        if lo < ymax:
            fig.add_hrect(y0=lo, y1=min(hi, ymax), fillcolor=COLORS[i], opacity=0.13, line_width=0, layer="below")


def outlook_fig(aqi_series: pd.Series, now: pd.Timestamp, back: int = 24, ahead: int = 48) -> go.Figure:
    s = aqi_series[(aqi_series.index >= now - pd.Timedelta(hours=back)) & (aqi_series.index <= now + pd.Timedelta(hours=ahead))].dropna()
    past, future = s[s.index <= now], s[s.index >= now.floor("h")]
    names = lambda v: [CATEGORIES[i] for i in category_index(v.to_numpy())]
    ymax = max(150.0, float(s.max()) * 1.15)
    fig = go.Figure()
    _bands(fig, ymax)
    fig.add_trace(go.Scatter(x=past.index, y=past.values, name="So far", mode="lines", line=dict(color="#1F3A70", width=3),
                             customdata=names(past), hovertemplate="%{x|%a %d %b, %I %p}<br><b>AQI %{y:.0f}</b> · %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=future.index, y=future.values, name="Expected", mode="lines",
                             line=dict(color="#B3262E", width=3, dash="dot"), customdata=names(future),
                             hovertemplate="%{x|%a %d %b, %I %p}<br><b>AQI %{y:.0f}</b> · %{customdata}<extra></extra>"))
    fig.add_shape(type="line", x0=now, x1=now, y0=0, y1=1, yref="paper", line=dict(color="#111", width=1.5, dash="dash"))
    fig.add_annotation(x=now, y=1, yref="paper", text="Now", showarrow=False, yshift=12, font=dict(size=12))
    fig.update_yaxes(range=[0, ymax], title="AQI")
    fig.update_xaxes(tickformat="%a %d\n%I %p", showgrid=False)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), hovermode="closest", dragmode="pan",
                      legend=dict(orientation="h", y=1.12, x=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def pollutant_fig(sub_indices: dict, conc: dict, dominant: str | None) -> go.Figure:
    items = sorted(sub_indices.items(), key=lambda kv: kv[1])
    names = [friendly_name(k) + (" ⭐" if k == dominant else "") for k, _ in items]
    vals = [v for _, v in items]
    cols = [COLORS[int(category_index([v])[0])] for v in vals]
    hover = [f"{friendly_name(k)}: {conc.get(k, float('nan')):.1f} {UNITS.get(k, '')}<br>Pollution score {v:.0f}" for k, v in items]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=cols, text=[f"{v:.0f}" for v in vals],
                           textposition="outside", hovertext=hover, hoverinfo="text"))
    fig.update_xaxes(range=[0, max(120, max(vals) * 1.2)], title="Pollution score (higher = worse)", showgrid=False)
    fig.update_layout(height=max(230, 48 * len(items) + 70), margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def cities_fig(df: pd.DataFrame) -> go.Figure:
    d = df.sort_values("aqi")
    fig = go.Figure(go.Bar(x=d["aqi"], y=d["city"], orientation="h", marker_color=[COLORS[i] for i in d["level"]],
                           text=[f"{v:.0f}" for v in d["aqi"]], textposition="outside",
                           customdata=[CATEGORIES[i] for i in d["level"]],
                           hovertemplate="<b>%{y}</b><br>AQI %{x:.0f} · %{customdata}<extra></extra>"))
    fig.update_xaxes(range=[0, max(150, d["aqi"].max() * 1.15)], showgrid=False, title="AQI")
    fig.update_layout(height=max(320, 30 * len(d) + 60), margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def heatmap_fig(pivot: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=pivot.values, x=list(pivot.columns), y=list(pivot.index), colorscale="YlOrRd",
                               text=np.round(pivot.values).astype("float"), texttemplate="%{text:.0f}",
                               hovertemplate="%{y}, %{x}<br>Average AQI %{z:.0f}<extra></extra>", colorbar=dict(title="AQI")))
    fig.update_layout(height=max(320, 26 * len(pivot) + 80), margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(autorange="reversed")
    return fig


def backtest_fig(hist: pd.DataFrame, fdf: pd.DataFrame) -> go.Figure:
    ymax = max(150.0, float(max(hist["AQI"].max(), fdf["high"].max())) * 1.12)
    fig = go.Figure()
    _bands(fig, ymax)
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["AQI"], mode="lines", name="What was measured",
                             line=dict(color="#1F3A70", width=3), hovertemplate="%{x|%d %b}: AQI %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=fdf["date"], y=fdf["forecast_aqi"], mode="markers+lines", name="Our AI forecast (likely range)",
                             line=dict(color="#B3262E", dash="dot"), marker=dict(size=10, color="#B3262E"),
                             error_y=dict(type="data", symmetric=False, array=(fdf["high"] - fdf["forecast_aqi"]).tolist(),
                                          arrayminus=(fdf["forecast_aqi"] - fdf["low"]).tolist(), color="#B3262E"),
                             hovertemplate="%{x|%d %b}: forecast %{y:.0f}<extra></extra>"))
    known = fdf.dropna(subset=["actual_aqi"])
    if len(known):
        fig.add_trace(go.Scatter(x=known["date"], y=known["actual_aqi"], mode="markers", name="What actually happened",
                                 marker=dict(size=14, symbol="circle-open", line=dict(width=3, color="#1F3A70")),
                                 hovertemplate="%{x|%d %b}: actual %{y:.0f}<extra></extra>"))
    fig.update_yaxes(range=[0, ymax], title="AQI")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.12, x=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig
