"""Paired Wilcoxon signed-rank tests between strategies (proposal §4.4).

Rows of results.csv are paired on every identifying column except the one being compared
(by default: dataset, seed, fold, learner, class_weight, ablation). Pairs cover seeds and grid
cells, as the proposal says ("across seeds and grid cells").
"""
import pandas as pd
from scipy.stats import wilcoxon

PAIR_KEYS = ("dataset", "seed", "fold", "learner", "class_weight", "ablation")


def paired_wilcoxon(df: pd.DataFrame, metric: str, col: str, a, b, keys=PAIR_KEYS):
    """Compare value `a` vs `b` of column `col` (e.g. strategy 'ova' vs 'softmax') on `metric`.

    Returns dict(n_pairs, median_diff (a - b), statistic, p_value). keys that equal `col`
    are dropped from the pairing.
    """
    keys = [k for k in keys if k != col and k in df.columns]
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


def wilcoxon_table(df, metric, col, pairs, keys=PAIR_KEYS):
    """One row per (a, b) in pairs."""
    return pd.DataFrame([{"a": a, "b": b, "metric": metric,
                          **paired_wilcoxon(df, metric, col, a, b, keys)} for a, b in pairs])