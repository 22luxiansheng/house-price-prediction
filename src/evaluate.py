"""Metrics and traditional ML baselines for an honest comparison.

Baselines use the exact same CV folds and the same leakage-free protocol as
the neural network: every transformer is fit on the fold's training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Config


# ---------------------------------------------------------------------------
# Metrics (all reported in *dollar* space, as in the Kaggle competition)
# ---------------------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def rmsle(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)


def compute_metrics(y_true_dollar, y_pred_dollar) -> dict:
    """Metrics from predictions in log space, reported in dollars."""
    return {
        "RMSE($)": rmse(y_true_dollar, y_pred_dollar),
        "RMSLE": rmsle(y_true_dollar, y_pred_dollar),
        "MAE($)": mae(y_true_dollar, y_pred_dollar),
        "R2": r2(y_true_dollar, y_pred_dollar),
    }


# ---------------------------------------------------------------------------
# Baseline models
# ---------------------------------------------------------------------------
def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        [
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numeric),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical),
        ]
    )


def _baseline_models() -> dict:
    return {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, max_depth=None, n_jobs=-1, random_state=0
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, random_state=0
        ),
    }


def run_baselines(train_df, test_df, feats, cfg: Config, logger=None):
    """CV every baseline on the same folds.  Returns
    {name: {"metrics": {...}, "oof": ndarray, "test_pred": ndarray}}."""
    y_log = np.log1p(train_df[cfg.target].to_numpy(dtype=np.float64))
    y_dollar = train_df[cfg.target].to_numpy(dtype=np.float64)
    kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    folds = list(kf.split(train_df))

    results = {}
    for name, estimator in _baseline_models().items():
        oof = np.zeros(len(train_df))
        test_pred = np.zeros(len(test_df))
        for tr_idx, va_idx in folds:
            X_tr = train_df.iloc[tr_idx][feats]
            X_va = train_df.iloc[va_idx][feats]
            X_te = test_df[feats]

            pipe = Pipeline([
                ("pre", _build_preprocessor(X_tr)),
                ("model", estimator),
            ])
            pipe.fit(X_tr, y_log[tr_idx])
            oof[va_idx] = pipe.predict(X_va)
            test_pred += pipe.predict(X_te) / cfg.n_folds

        metrics = compute_metrics(y_dollar, np.expm1(oof))
        results[name] = {"metrics": metrics, "oof": oof, "test_pred": test_pred}
        if logger is not None:
            logger.info(
                "%-22s | RMSE($)=%-10.2f | RMSLE=%.4f | R2=%.4f",
                name, metrics["RMSE($)"], metrics["RMSLE"], metrics["R2"],
            )
    return results
