"""Fit / evaluate one model on one split and return a results-CSV row (CLAUDE.md §8).

This is the piece the experiment runner (Omkumar, src/runner.py) can call for every model.
It standardizes with train statistics only, times fit and predict, and fills the metric
columns of src.results.COLUMNS. Calibration columns are filled only for models that have
predict_proba (LR); SVM rows leave log_loss, ece, n_iter, converged empty.
"""
import time

import numpy as np

from src.data import standardize
from src.eval.metrics import calibration_metrics, classification_metrics


def has_proba(model) -> bool:
    """LR models with a real distribution. OvA aggregation='raw' and SVMs return False."""
    if getattr(model, "learner", None) in ("linear_svm", "rbf_svm"):
        return False
    return getattr(model, "aggregation", None) != "raw"


def fit_predict(model, X_tr, y_tr, X_te, sample_weight=None, want_proba=True):
    """Fit on standardized train, predict standardized test. Returns (y_pred, proba|None, t_fit, t_inf).
    t_inf covers predict (+ predict_proba when requested)."""
    X_tr, X_te = standardize(X_tr, X_te)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr, sample_weight=sample_weight)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = model.predict(X_te)
    proba = model.predict_proba(X_te) if (want_proba and has_proba(model)) else None
    t_inf = time.perf_counter() - t0
    return y_pred, proba, t_fit, t_inf


def evaluate_split(model, X, y, split, K: int, sample_weight=None, extra: dict | None = None):
    """Evaluate `model` on split.train -> split.test. Returns (row dict, proba or None).

    `extra` holds the identifying columns (run_id, track, ablation, dataset, learner, strategy,
    aggregation, class_weight, hyperparams, seed, ...); they are copied into the row unchanged.
    """
    tr, te = split.train, split.test
    sw = None if sample_weight is None else np.asarray(sample_weight)[tr]
    y_pred, proba, t_fit, t_inf = fit_predict(model, X[tr], y[tr], X[te], sw)
    row = dict(extra or {})
    row.update(fold=split.fold, n_train=len(tr), n_test=len(te), K=K, d=X.shape[1],
               train_time_s=t_fit, infer_time_s=t_inf)
    row.update(classification_metrics(y[te], y_pred, K))
    if proba is not None:
        row.update(calibration_metrics(y[te], proba))
    if hasattr(model, "converged_") and getattr(model, "learner", "lr") == "lr":
        row.update(n_iter=model.n_iter_, converged=bool(model.converged_))
    return row, proba