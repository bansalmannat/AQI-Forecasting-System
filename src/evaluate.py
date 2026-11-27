"""Metrics and plots.

Regression metrics say how far off the AQI number is.  Category / alert metrics say whether people
would have been given the right health message - which is what actually matters for the use case.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score

from src.aqi import AQI_MAX, CATEGORIES, category_index

ALERT_THRESHOLD = 200   # "Poor" or worse = AQI above 200


def clip_aqi(pred):
    return np.clip(np.asarray(pred, dtype=float), 0, AQI_MAX)


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, dtype=float), clip_aqi(y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def category_metrics(y_true, y_pred) -> dict:
    """Turn both numbers into CPCB categories and compare them (+ a 'Poor or worse' alert score)."""
    t, p = category_index(y_true), category_index(clip_aqi(y_pred))
    labels = sorted(set(t) | set(p))
    y_t, y_p = np.asarray(y_true, dtype=float), clip_aqi(y_pred)
    alert_t, alert_p = y_t > ALERT_THRESHOLD, y_p > ALERT_THRESHOLD
    tp = int((alert_t & alert_p).sum())
    precision = tp / alert_p.sum() if alert_p.sum() else float("nan")
    recall = tp / alert_t.sum() if alert_t.sum() else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else float("nan")
    return {
        "category_accuracy": float((t == p).mean()),
        "within_one_category": float((np.abs(t - p) <= 1).mean()),
        "macro_f1": float(f1_score(t, p, labels=labels, average="macro", zero_division=0)),
        "alert_precision": float(precision),
        "alert_recall": float(recall),
        "alert_f1": float(f1),
        "alert_events": int(alert_t.sum()),
    }


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(category_index(y_true), category_index(clip_aqi(y_pred)), labels=list(range(len(CATEGORIES))))


def error_by_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """MAE and sample count per group (e.g. city or year). `df` needs y_true, y_pred and the group column."""
    g = df.assign(abs_err=(df["y_true"] - df["y_pred"]).abs()).groupby(group)
    return g.agg(MAE=("abs_err", "mean"), n=("abs_err", "size")).reset_index().sort_values("MAE")


# ----------------------------------------------------------------------------- plots
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_leaderboard(lb: pd.DataFrame, path):
    d = lb[lb["task"].str.startswith("forecast")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=d, x="task", y="MAE", hue="model", ax=ax)
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("MAE on test period (AQI points, lower is better)")
    ax.set_title("Model comparison on unseen data")
    ax.legend(fontsize=8, title=None)
    _save(fig, path)


def plot_pred_vs_actual(y_true, y_pred, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_true, clip_aqi(y_pred), s=6, alpha=0.35)
    lim = [0, AQI_MAX]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI"); ax.set_title(title)
    _save(fig, path)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CATEGORIES, yticklabels=CATEGORIES, ax=ax, cbar=False)
    ax.set_xlabel("Predicted category"); ax.set_ylabel("Actual category"); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    _save(fig, path)


def plot_city_error(per_city: pd.DataFrame, title, path):
    d = per_city.sort_values("MAE")
    fig, ax = plt.subplots(figsize=(7, max(4, 0.28 * len(d))))
    ax.barh(d["City"], d["MAE"], color="#1F3A70")
    ax.set_xlabel("MAE (AQI points)"); ax.set_title(title)
    _save(fig, path)


def plot_timeseries(dates, y_true, y_pred, city, path):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(dates, y_true, label="Actual", color="#1F3A70", lw=1.4)
    ax.plot(dates, clip_aqi(y_pred), label="Predicted (next day)", color="#B3262E", lw=1.2, alpha=0.9)
    ax.set_title(f"{city}: next-day forecast vs reality (test period)")
    ax.set_ylabel("AQI"); ax.legend()
    fig.autofmt_xdate()
    _save(fig, path)


def plot_importance(imp: pd.DataFrame, title, path):
    d = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["feature"], d["importance"], color="#1F3A70")
    ax.set_xlabel("Increase in MAE when the feature is shuffled"); ax.set_title(title)
    _save(fig, path)
