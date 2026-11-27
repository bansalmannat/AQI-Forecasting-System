"""Model zoo, baselines and hyper-parameter tuning.

Every model is a scikit-learn Pipeline = preprocessing + estimator.  Preprocessing (median
imputation, scaling, one-hot encoding) lives INSIDE the pipeline, so during validation it is
fitted on training data only - no information leaks from the validation or test period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import RANDOM_STATE


# ----------------------------------------------------------------------------- baselines
class Persistence(BaseEstimator, RegressorMixin):
    """'Tomorrow will be like today': the standard sanity-check baseline for any forecast."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X["AQI_t"].to_numpy(dtype=float)


class Climatology(BaseEstimator, RegressorMixin):
    """Average AQI of the same city in the same calendar month (learned from training data)."""

    def __init__(self, horizon: int = 1):
        self.horizon = horizon

    def _month(self, X):
        return (pd.to_datetime(X["Date"]) + pd.Timedelta(days=self.horizon)).dt.month.to_numpy()

    def fit(self, X, y):
        d = pd.DataFrame({"City": X["City"].to_numpy(), "month": self._month(X), "y": np.asarray(y, dtype=float)})
        self.table_ = d.groupby(["City", "month"])["y"].mean().to_dict()
        self.city_ = d.groupby("City")["y"].mean().to_dict()
        self.global_ = float(np.nanmean(d["y"]))
        return self

    def predict(self, X):
        months, cities = self._month(X), X["City"].to_numpy()
        return np.array([
            self.table_.get((c, m), self.city_.get(c, self.global_)) for c, m in zip(cities, months)
        ])


class FormulaBaseline(BaseEstimator, RegressorMixin):
    """Nowcast baseline with NO machine learning: apply the CPCB breakpoint formula to today's readings."""

    def fit(self, X, y):
        self.fallback_ = float(np.nanmedian(np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        return X["AQI_proxy"].fillna(self.fallback_).to_numpy(dtype=float)


# ----------------------------------------------------------------------------- learned models
def make_preprocessor(numeric, categorical, scale: bool = False) -> ColumnTransformer:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(steps), list(numeric))]
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categorical)))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_models(numeric, categorical, fast: bool = False) -> dict:
    """The candidate models.  Ridge = interpretable linear baseline; the other two are tree ensembles."""
    return {
        "Ridge": Pipeline([
            ("prep", make_preprocessor(numeric, categorical, scale=True)),
            ("model", Ridge(alpha=1.0)),
        ]),
        "RandomForest": Pipeline([
            ("prep", make_preprocessor(numeric, categorical)),
            ("model", RandomForestRegressor(
                n_estimators=100 if fast else 300, min_samples_leaf=3, max_features=0.5,
                n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", make_preprocessor(numeric, categorical)),
            ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]),
    }


def tune_hist_gradient_boosting(estimator, X, y, folds, n_iter: int = 12):
    """Randomised search over time-based folds, optimising MAE.  Returns (best_pipeline, best_params, cv_mae)."""
    space = {
        "model__learning_rate": loguniform(0.03, 0.2),
        "model__max_iter": [200, 400, 600],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100],
        "model__l2_regularization": [0.0, 0.1, 1.0],
        "model__max_depth": [None, 6, 10],
    }
    search = RandomizedSearchCV(
        estimator, space, n_iter=n_iter, cv=folds, scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE, n_jobs=1, refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, float(-search.best_score_)
