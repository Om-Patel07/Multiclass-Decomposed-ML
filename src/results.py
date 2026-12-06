"""Shared results CSV format. Every experiment writes rows through append_rows().

One row = one (dataset/cell, model, strategy, variant, seed, fold) evaluation on held-out data.
Metrics that do not apply (e.g. log_loss / ece for SVMs) are left empty.
"""
import csv
import json
from datetime import datetime, timezone

from src import config

COLUMNS = [
    "timestamp",        # UTC ISO time the row was written
    "track",            # 1A1B_grid | 1C_scaling | 2_real | 2d_vis
    "ablation",         # none | A1 | A2 | A3 | A4
    "dataset",          # syn_<imbalance>_<overlap> | syn_scaling_K<K> | syn2d_<overlap> | dry_bean | glass | wine
    "imbalance",        # balanced | moderate | severe | (empty for real data)
    "overlap",          # low | medium | high | (empty for real data)
    "K",
    "d",
    "learner",          # lr | linear_svm | rbf_svm
    "strategy",         # ova | ovo | softmax
    "aggregation",      # OvA: raw | sum_norm | softmax_logits ; OvO: vote | norm_vote | coupling ; softmax: (empty)
    "class_weight",     # none | balanced
    "hyperparams",      # JSON, e.g. {"lambda": 0.01} or {"C": 1.0, "gamma": 0.1}
    "seed",
    "fold",
    "n_train",
    "n_test",
    "macro_f1",
    "balanced_acc",
    "log_loss",         # LR only
    "ece",              # LR only, 15 equal-width bins
    "per_class_recall", # JSON list, index = class label
    "train_time_s",
    "infer_time_s",
    "n_iter",           # LR solver iterations (max over sub-problems); empty for SVM
    "converged",        # LR: True if ||grad|| < 1e-5 before T=5000; empty for SVM
]


def _encode(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value)
    return value


def append_rows(rows, path=config.RESULTS_CSV):
    """Append dict rows. Unknown keys raise; missing keys are written empty."""
    rows = list(rows)
    for r in rows:
        extra = set(r) - set(COLUMNS)
        if extra:
            raise KeyError(f"unknown result columns: {sorted(extra)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r in rows:
            w.writerow({c: _encode(r.get(c, now if c == "timestamp" else None)) for c in COLUMNS})
