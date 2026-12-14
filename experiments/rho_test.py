"""H2 / contribution (ii): does the decomposition-induced imbalance rho_k predict OvA's loss in recall?

rho_k = (1 - pi_k) / pi_k from the generating priors of each grid cell (proposal §3.3; class counts
are sampled, so realized ratios vary a little). Unit of analysis: one class k in one split
(grid cell, seed, fold): 9 cells x 25 splits x 4 classes = 900 points per comparison.

Two tests, on LR (same base learner, controlled comparison):
  1. gap_k = recall_k(B) - recall_k(OvA) for B in {Softmax, OvO}, paired on the same split.
     Spearman correlation of gap_k with rho_k, and the OLS slope of gap_k on log10(rho_k).
     H2 predicts a positive correlation: the OvA penalty grows with rho_k.
  2. Per strategy, OLS slope of recall_k on log10(rho_k): H2 predicts a steeper (more negative)
     slope for OvA.
Both are run for class_weight none (main comparison, ablation "none") and balanced (ablation A3),
overall and per overlap level.

    python -m experiments.rho_test        # also called by experiments.make_tables
"""
import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.eval.tables import load_results, write_table

LR = {"ova": "OvA", "ovo": "OvO", "softmax": "Softmax"}


def per_class(df):
    """One row per (dataset, seed, fold, strategy, class k) with recall and rho_k."""
    out = []
    for r in df.itertuples():
        pri = np.array(config.IMBALANCE_LEVELS[r.imbalance])
        for k, rec in enumerate(r.per_class_recall or []):
            out.append({"dataset": r.dataset, "overlap": r.overlap, "seed": r.seed, "fold": r.fold,
                        "strategy": r.strategy, "k": k, "rho": (1 - pri[k]) / pri[k],
                        "recall": rec})
    return pd.DataFrame(out)


def gap_rows(pc, label):
    key = ["dataset", "overlap", "seed", "fold", "k", "rho"]
    w = pc.pivot_table(index=key, columns="strategy", values="recall").reset_index()
    rows = []
    for b in ("softmax", "ovo"):
        for ovl in ("all", "low", "medium", "high"):
            d = w if ovl == "all" else w[w["overlap"] == ovl]
            gap = d[b] - d["ova"]
            sp = stats.spearmanr(d["rho"], gap)
            lr = stats.linregress(np.log10(d["rho"]), gap)
            rows.append({"class_weight": label, "comparison": f"{LR[b]} - OvA", "overlap": ovl,
                         "n": len(d), "mean_gap": round(gap.mean(), 4),
                         "spearman_r": round(sp.statistic, 3), "spearman_p": f"{sp.pvalue:.2e}",
                         "slope_per_log10_rho": round(lr.slope, 4), "slope_p": f"{lr.pvalue:.2e}"})
    return rows


def slope_rows(pc, label):
    rows = []
    for ovl in ("all", "low", "medium", "high"):
        d = pc if ovl == "all" else pc[pc["overlap"] == ovl]
        for s, g in d.groupby("strategy"):
            lr = stats.linregress(np.log10(g["rho"]), g["recall"])
            rows.append({"class_weight": label, "overlap": ovl, "strategy": LR[s], "n": len(g),
                         "slope_per_log10_rho": round(lr.slope, 4),
                         "slope_95ci": f"[{lr.slope - 1.96 * lr.stderr:.3f}, "
                                       f"{lr.slope + 1.96 * lr.stderr:.3f}]",
                         "r2": round(lr.rvalue ** 2, 3)})
    return rows


def h2_rho_tables(df):
    grid = df[(df["track"] == "1A1B_grid") & (df["learner"] == "lr")]
    sets = [("none", grid[(grid["ablation"] == "none")]),
            ("balanced", grid[(grid["ablation"] == "A3") & (grid["class_weight"] == "balanced")])]
    gaps, slopes = [], []
    for label, d in sets:
        if d.empty:
            print(f"rho test: no rows for class_weight {label}")
            continue
        pc = per_class(d)
        gaps += gap_rows(pc, label)
        slopes += slope_rows(pc, label)
    if gaps:
        print(write_table(pd.DataFrame(gaps), "H2_rho_gap",
                          "H2: recall gap (B - OvA) per class vs rho_k, LR, synthetic grid"))
        print(write_table(pd.DataFrame(slopes), "H2_rho_slope",
                          "H2: per-class recall vs log10(rho_k), OLS slope per LR strategy"))


if __name__ == "__main__":
    h2_rho_tables(load_results())
