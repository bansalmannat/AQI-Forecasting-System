"""End-to-end training script.

    python -m src.train                  # full run (a few minutes)
    python -m src.train --fast           # quick run for a smoke test
    python -m src.train --data path/to/city_day.csv

What it does
1. load + clean the data and write a data-quality report
2. build features and targets (nowcast + 1/2/3-day-ahead forecasts)
3. for every task: fit baselines and candidate models on the TRAINING years, choose the best learned
   model by time-based cross-validation (never by peeking at the test set), then report test scores
4. refit the chosen model on all data and save it for the app
5. save metrics, plots and metadata for the report and dashboard
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from config import DATA_PATH, HORIZONS, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TRAIN_END
from src import evaluate as ev
from src.aqi import category_index
from src.cv import split_by_date, time_folds
from src.data import clean, load_raw
from src.features import build_features, task_columns
from src.models import (Climatology, FormulaBaseline, Persistence, build_models, make_preprocessor,
                        tune_hist_gradient_boosting)


def _jsonable(o):
    """Recursively convert numpy types and NaN to JSON-friendly values."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run_task(task: str, feats: pd.DataFrame, horizon: int, fast: bool, log=print) -> dict:
    kind = "nowcast" if task == "nowcast" else "forecast"
    numeric, categorical = task_columns(kind)
    target = "AQI" if kind == "nowcast" else f"target_h{horizon}"
    need = list(dict.fromkeys(numeric + categorical + ["Date", "City", "AQI_t", "AQI_proxy"]))

    valid = feats[target].notna()
    if kind == "forecast":
        valid &= feats["AQI_t"].notna()           # fair comparison with the persistence baseline
    data = feats[valid].reset_index(drop=True)

    train_m, test_m = split_by_date(data["Date"], horizon, TRAIN_END)
    X_train, y_train = data.loc[train_m, need].reset_index(drop=True), data.loc[train_m, target].to_numpy(float)
    X_test, y_test = data.loc[test_m, need].reset_index(drop=True), data.loc[test_m, target].to_numpy(float)
    if len(X_test) == 0 or len(X_train) == 0:
        raise ValueError(f"{task}: empty train/test split - check TRAIN_END in config.py")
    log(f"[{task}] train rows={len(X_train):,}  test rows={len(X_test):,}")

    folds = time_folds(X_train["Date"], n_splits=3 if fast else 4, gap_days=max(horizon, 1))

    # ---- baselines (no learning, or trivially simple)
    if kind == "nowcast":
        baselines = {"CPCB formula (no ML)": FormulaBaseline()}
    else:
        baselines = {"Persistence": Persistence(), "Climatology": Climatology(horizon)}
    preds, cv_mae, fitted = {}, {}, {}
    for name, est in baselines.items():
        est.fit(X_train, y_train)
        preds[name] = est.predict(X_test)

    # ---- learned models: choose by CV on the training years
    learned = build_models(numeric, categorical, fast)
    for name, est in learned.items():
        t0 = time.time()
        cv_mae[name] = float(-cross_val_score(est, X_train, y_train, cv=folds,
                                              scoring="neg_mean_absolute_error").mean())
        est.fit(X_train, y_train)
        fitted[name], preds[name] = est, est.predict(X_test)
        log(f"    {name:<22} CV MAE={cv_mae[name]:7.2f}   ({time.time() - t0:.0f}s)")
    t0 = time.time()
    tuned, params, tuned_cv = tune_hist_gradient_boosting(
        clone(learned["HistGradientBoosting"]), X_train, y_train, folds, n_iter=6 if fast else 12)
    fitted["HGB (tuned)"], preds["HGB (tuned)"], cv_mae["HGB (tuned)"] = tuned, tuned.predict(X_test), tuned_cv
    log(f"    {'HGB (tuned)':<22} CV MAE={tuned_cv:7.2f}   ({time.time() - t0:.0f}s)")

    best = min(cv_mae, key=cv_mae.get)
    log(f"    -> chosen by cross-validation: {best}")

    rows = []
    for name, p in preds.items():
        rows.append({
            "task": task, "model": name, "type": "baseline" if name in baselines else "learned",
            "cv_MAE": cv_mae.get(name, np.nan), "chosen": name == best,
            **ev.regression_metrics(y_test, p), **ev.category_metrics(y_test, p),
        })

    chosen_pred = ev.clip_aqi(preds[best])
    pred_df = pd.DataFrame({"City": data.loc[test_m, "City"].to_numpy(), "Date": data.loc[test_m, "Date"].to_numpy(),
                            "y_true": y_test, "y_pred": chosen_pred})
    pred_df["year"] = pd.to_datetime(pred_df["Date"]).dt.year
    resid = y_test - chosen_pred

    # ---- deployment model: same recipe, refit on ALL labelled data
    prototype = tuned if best == "HGB (tuned)" else learned[best]
    deploy = clone(prototype).fit(data[need], data[target].to_numpy(float))

    return {
        "rows": rows, "best": best, "cv_mae": cv_mae, "deploy_model": deploy, "train_model": fitted[best],
        "numeric": numeric, "categorical": categorical, "pred_df": pred_df,
        "per_city": ev.error_by_group(pred_df, "City"), "per_year": ev.error_by_group(pred_df, "year"),
        "residual_q": {"q10": float(np.quantile(resid, 0.10)), "q90": float(np.quantile(resid, 0.90))},
        "X_test": X_test, "y_test": y_test, "chosen_pred": chosen_pred, "best_params": params,
    }


def direct_classifier(feats: pd.DataFrame, horizon: int) -> dict:
    """Compare 'regress then bucket' against a classifier trained directly on the health category."""
    numeric, categorical = task_columns("forecast")
    target = f"target_h{horizon}"
    need = list(dict.fromkeys(numeric + categorical))
    data = feats[feats[target].notna() & feats["AQI_t"].notna()].reset_index(drop=True)
    train_m, test_m = split_by_date(data["Date"], horizon, TRAIN_END)
    y_tr, y_te = data.loc[train_m, target].to_numpy(float), data.loc[test_m, target].to_numpy(float)
    clf = Pipeline([("prep", make_preprocessor(numeric, categorical)),
                    ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE))])
    clf.fit(data.loc[train_m, need], category_index(y_tr))
    pred = clf.predict(data.loc[test_m, need])
    true = category_index(y_te)
    a_t, a_p = true >= 3, pred >= 3
    tp = int((a_t & a_p).sum())
    return {
        "category_accuracy": float((true == pred).mean()),
        "within_one_category": float((np.abs(true - pred) <= 1).mean()),
        "alert_precision": float(tp / a_p.sum()) if a_p.sum() else float("nan"),
        "alert_recall": float(tp / a_t.sum()) if a_t.sum() else float("nan"),
    }


def run(data_path=DATA_PATH, models_dir=MODELS_DIR, reports_dir=REPORTS_DIR, fast: bool = False, log=print) -> dict:
    t_start = time.time()
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    fig_dir = reports_dir / "figures"
    for d in (models_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    log("1/4 loading and cleaning data ...")
    clean_df, dq = clean(load_raw(data_path))
    log(f"    {dq['raw_rows']:,} raw rows -> {dq['rows_with_known_aqi']:,} rows with a known AQI, "
        f"{len(dq['cities'])} cities, {dq['date_min']} to {dq['date_max']}")
    log(f"    AQI values above 500 (outside the official scale) capped: {dq['aqi_above_500_capped']}")

    log("2/4 building features ...")
    feats = build_features(clean_df)

    log("3/4 training and evaluating ...")
    meta = {"chosen": {}, "test_mae": {}, "residual_quantiles": {}, "feature_columns": {}}
    all_rows, extras = [], {}
    for task, h in [("nowcast", 0)] + [(f"forecast_h{h}", h) for h in HORIZONS]:
        res = run_task(task, feats, h, fast, log)
        all_rows += res["rows"]
        joblib.dump(res["deploy_model"], models_dir / f"{task}.joblib")
        joblib.dump(res["train_model"], models_dir / f"{task}_holdout.joblib")   # never saw 2019+, for honest back-tests
        best_row = next(r for r in res["rows"] if r["chosen"])
        meta["chosen"][task] = res["best"]
        meta["test_mae"][task] = best_row["MAE"]
        meta["residual_quantiles"][task] = res["residual_q"]
        meta["feature_columns"][task] = {"numeric": res["numeric"], "categorical": res["categorical"]}
        if task == "forecast_h1":
            extras = res
        if task == "nowcast":
            ev.plot_pred_vs_actual(res["y_test"], res["chosen_pred"], f"Nowcast ({res['best']}): predicted vs actual",
                                   fig_dir / "nowcast_pred_vs_actual.png")

    log("4/4 writing reports ...")
    lb = pd.DataFrame(all_rows)
    lb.to_csv(reports_dir / "leaderboard.csv", index=False)
    ev.plot_leaderboard(lb, fig_dir / "model_comparison.png")

    res = extras
    pdf = res["pred_df"]
    ev.plot_pred_vs_actual(pdf["y_true"], pdf["y_pred"], f"Next-day AQI ({res['best']})", fig_dir / "pred_vs_actual_h1.png")
    ev.plot_confusion(ev.confusion(pdf["y_true"], pdf["y_pred"]), "Next-day health category", fig_dir / "confusion_h1.png")
    ev.plot_city_error(res["per_city"], "Next-day MAE by city (test period)", fig_dir / "city_error_h1.png")
    city = pdf["City"].value_counts().index[0]
    if "Delhi" in set(pdf["City"]):
        city = "Delhi"
    sub = pdf[pdf["City"] == city].sort_values("Date")
    ev.plot_timeseries(sub["Date"], sub["y_true"], sub["y_pred"], city, fig_dir / "timeseries_h1.png")

    sample = res["X_test"].sample(min(1500, len(res["X_test"])), random_state=RANDOM_STATE)
    cols = res["numeric"] + res["categorical"]
    imp = permutation_importance(res["train_model"], sample[cols], res["y_test"][sample.index.to_numpy()],
                                 n_repeats=3, scoring="neg_mean_absolute_error", random_state=RANDOM_STATE, n_jobs=1)
    imp_df = (pd.DataFrame({"feature": cols, "importance": imp.importances_mean})
              .sort_values("importance", ascending=False).reset_index(drop=True))
    imp_df.to_csv(reports_dir / "feature_importance_h1.csv", index=False)
    ev.plot_importance(imp_df, f"What drives the next-day forecast? ({res['best']})", fig_dir / "importance_h1.png")

    clf = direct_classifier(feats, 1)
    best_h1 = next(r for r in all_rows if r["task"] == "forecast_h1" and r["chosen"])
    bucketed = {k: best_h1[k] for k in ("category_accuracy", "within_one_category", "alert_precision", "alert_recall")}

    metrics = {
        "data_quality": dq,
        "leaderboard": all_rows,
        "per_city_h1": res["per_city"].to_dict("records"),
        "per_year_h1": res["per_year"].to_dict("records"),
        "top_features_h1": imp_df.head(15).to_dict("records"),
        "classifier_vs_bucketed_h1": {"direct_classifier": clf, "regress_then_bucket": bucketed},
        "best_params_h1": {k: (None if v is None else v) for k, v in res["best_params"].items()},
    }
    (reports_dir / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2))
    meta.update({
        "trained_at": datetime.now().isoformat(timespec="seconds"), "train_end": TRAIN_END, "horizons": HORIZONS,
        "cities": dq["cities"], "date_min": dq["date_min"], "date_max": dq["date_max"], "fast_mode": fast,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    })
    (models_dir / "metadata.json").write_text(json.dumps(_jsonable(meta), indent=2))
    log(f"done in {time.time() - t_start:.0f}s.  Models -> {models_dir}   Reports -> {reports_dir}")
    return {"leaderboard": lb, "metadata": meta, "metrics": metrics}


def main():
    ap = argparse.ArgumentParser(description="Train and evaluate the AQI forecasting models.")
    ap.add_argument("--data", default=str(DATA_PATH), help="path to city_day.csv")
    ap.add_argument("--fast", action="store_true", help="smaller/faster settings for a quick smoke test")
    args = ap.parse_args()
    run(args.data, fast=args.fast)


if __name__ == "__main__":
    main()
