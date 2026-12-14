"""Evaluation metrics (proposal §4.4, CLAUDE.md §7).

Classification (all models): Macro-F1, Balanced Accuracy, per-class recall.
Calibration (LR only):        multiclass log-loss, ECE with M = 15 equal-width bins, reliability curve.
Decomposition imbalance:      rho_k = (N - N_k) / N_k for OvA (proposal §3.3).

    Macro-F1 = (1/K) sum_k 2 P_k R_k / (P_k + R_k)        BA = (1/K) sum_k R_k
    LogLoss  = -(1/N) sum_i log p_hat_{i, y_i}
    ECE      = sum_m (|B_m| / N) |acc(B_m) - conf(B_m)|
ECE/reliability use confidence = max_k p_hat_ik and prediction = argmax_k p_hat_ik (Guo et al. 2017).
Bins are ((m-1)/M, m/M], with confidence 0 put in the first bin.
"""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from src import config

EPS = 1e-15  # log-loss clip so log(0) cannot occur


def macro_f1(y_true, y_pred, K: int) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(K), average="macro", zero_division=0))


def balanced_accuracy(y_true, y_pred, K: int) -> float:
    """Mean per-class recall over the K classes. Same as sklearn's when every class is in y_true."""
    return float(np.mean(per_class_recall(y_true, y_pred, K)))


def per_class_recall(y_true, y_pred, K: int) -> list:
    r = recall_score(y_true, y_pred, labels=np.arange(K), average=None, zero_division=0)
    return [float(v) for v in r]


def log_loss(y_true, proba) -> float:
    proba = np.asarray(proba, dtype=np.float64)
    p = np.clip(proba[np.arange(len(y_true)), np.asarray(y_true)], EPS, 1.0)
    return float(-np.mean(np.log(p)))


def reliability_curve(y_true, proba, n_bins: int = config.ECE_BINS):
    """Per-bin (count, mean confidence, accuracy) for the top-label confidence.

    Returns dict of arrays of length n_bins: edges (n_bins + 1), count, conf, acc
    (conf and acc are NaN for empty bins).
    """
    proba = np.asarray(proba, dtype=np.float64)
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == np.asarray(y_true)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin m holds conf in (edges[m], edges[m+1]]; conf == 0 goes to bin 0
    b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    count = np.bincount(b, minlength=n_bins).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.bincount(b, weights=conf, minlength=n_bins) / count
        acc = np.bincount(b, weights=correct, minlength=n_bins) / count
    return {"edges": edges, "count": count, "conf": mean_conf, "acc": acc}


def ece(y_true, proba, n_bins: int = config.ECE_BINS) -> float:
    c = reliability_curve(y_true, proba, n_bins)
    nz = c["count"] > 0
    return float(np.sum(c["count"][nz] / c["count"].sum() * np.abs(c["acc"][nz] - c["conf"][nz])))


def ova_imbalance_ratio(y, K: int) -> np.ndarray:
    """rho_k = (N - N_k) / N_k for each class k (proposal §3.3). inf if a class is absent."""
    counts = np.bincount(np.asarray(y), minlength=K).astype(float)
    with np.errstate(divide="ignore"):
        return (counts.sum() - counts) / counts


def classification_metrics(y_true, y_pred, K: int) -> dict:
    return {"macro_f1": macro_f1(y_true, y_pred, K),
            "balanced_acc": balanced_accuracy(y_true, y_pred, K),
            "per_class_recall": per_class_recall(y_true, y_pred, K)}


def calibration_metrics(y_true, proba) -> dict:
    return {"log_loss": log_loss(y_true, proba), "ece": ece(y_true, proba)}