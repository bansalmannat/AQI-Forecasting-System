"""Time-aware validation.

Random K-fold would let the model "see the future" (e.g. train on Tuesday and test on Monday).
Here every validation fold lies strictly AFTER its training data, and a small gap (embargo)
separates them because a forecast target reaches `gap_days` into the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_folds(dates, n_splits: int = 4, min_train_days: int = 540, gap_days: int = 3):
    """Expanding-window folds over a panel of cities, split on calendar dates.

    Returns a list of (train_idx, val_idx) positional index arrays.
    """
    d = pd.to_datetime(pd.Series(np.asarray(dates))).reset_index(drop=True)
    start = d.min() + pd.Timedelta(days=min_train_days)
    edges = pd.date_range(start, d.max(), periods=n_splits + 1)
    gap = pd.Timedelta(days=gap_days)
    folds = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = k == len(edges) - 2
        train = np.flatnonzero((d < lo - gap).to_numpy())
        val_mask = (d >= lo) & ((d <= hi) if last else (d < hi))
        val = np.flatnonzero(val_mask.to_numpy())
        if len(train) and len(val):
            folds.append((train, val))
    if not folds:
        raise ValueError("Not enough history to build time-based validation folds.")
    return folds


def split_by_date(dates, horizon: int, train_end: str):
    """Chronological train/test masks.

    Train rows must have their *target* (date + horizon) on or before `train_end`, otherwise the
    training targets would overlap the test period.  Test rows are strictly after `train_end`.
    """
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    end = pd.Timestamp(train_end)
    train = (d <= end - pd.Timedelta(days=horizon)).to_numpy()
    test = (d > end).to_numpy()
    return train, test
