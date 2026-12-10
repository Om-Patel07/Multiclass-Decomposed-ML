"""Paired Wilcoxon signed-rank tests between strategies (proposal §4.4).

Rows of results.csv are paired on every identifying column except the one being compared
(dataset, seed, fold, learner, class_weight, ablation). Pairs cover seeds and grid cells, as the
proposal says ("across seeds and grid cells").

Unit of analysis (report, Section IV-B): the outer folds of one seed share most of their training
data, so fold-level results are not independent. By default (unit="seed") the metric is first
averaged over the folds of each seed, and the test runs over independent (dataset, seed) units:
45 on the synthetic grid (9 cells x 5 seeds, each seed a fresh sample) and 60 over all twelve
datasets. unit="fold" reproduces the older fold-level test (225 / 280 pairs), whose p-values
overstate the evidence.
"""
import pandas as pd
from scipy.stats import wilcoxon

PAIR_KEYS = ("dataset", "seed", "fold", "learner", "class_weight", "ablation")


def paired_wilcoxon(df: pd.DataFrame, metric: str, col: str, a, b, keys=PAIR_KEYS, unit="seed"):
    """Compare value `a` vs `b` of column `col` (e.g. strategy 'ova' vs 'softmax') on `metric`.

    unit="seed" (default): average `metric` over folds within each (dataset, seed, ...) first and
    pair the averages. unit="fold": pair individual splits.
    Returns dict(n_pairs, median_diff (a - b), statistic, p_value). keys that equal `col`
    are dropped from the pairing.
    """
    if unit not in ("seed", "fold"):
        raise ValueError("unit must be 'seed' or 'fold'")
    keys = [k for k in keys if k != col and k in df.columns]
    if unit == "seed" and "fold" in keys:
        keys = [k for k in keys if k != "fold"]
        df = df.groupby(keys + [col], dropna=False)[metric].mean().reset_index()
    A = df[df[col] == a].set_index(keys)[metric]
    B = df[df[col] == b].set_index(keys)[metric]
    if A.index.has_duplicates or B.index.has_duplicates:
        raise ValueError(f"pairing keys {keys} are not unique; filter (e.g. aggregation) first")
    j = pd.concat([A.rename("a"), B.rename("b")], axis=1, join="inner").dropna()
    diff = j["a"] - j["b"]
    if len(j) == 0 or (diff == 0).all():
        return {"n_pairs": len(j), "median_diff": float(diff.median()) if len(j) else float("nan"),
                "statistic": float("nan"), "p_value": float("nan")}
    res = wilcoxon(j["a"], j["b"], zero_method="wilcox", alternative="two-sided")
    return {"n_pairs": len(j), "median_diff": float(diff.median()),
            "statistic": float(res.statistic), "p_value": float(res.pvalue)}


def wilcoxon_table(df, metric, col, pairs, keys=PAIR_KEYS, unit="seed"):
    """One row per (a, b) in pairs."""
    return pd.DataFrame([{"a": a, "b": b, "metric": metric, "unit": unit,
                          **paired_wilcoxon(df, metric, col, a, b, keys, unit)} for a, b in pairs])