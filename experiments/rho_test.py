"""H2 / contribution (ii): does the decomposition-induced imbalance rho_k predict OvA's loss in recall?

rho_k = (1 - pi_k) / pi_k from the generating priors of each grid cell (proposal §3.3; class counts
are sampled, so realized ratios vary a little).

Unit of analysis (report, Section IV-C). The outer folds of one seed share training data, and the
classes of one split share a confusion matrix, so neither folds nor classes are independent. We
therefore
  * average each class's recall over the folds of a seed: one point per (cell, seed, class k),
    i.e. 3 cells x 5 seeds x 4 classes = 60 points per overlap level (180 over all levels);
  * compute 95% confidence intervals with a cluster bootstrap that resamples whole (cell, seed)
    units (all 4 classes of a unit stay together), B = 2,000 resamples;
  * report Spearman correlations as descriptive statistics only (no p-values), because the
    classes inside a unit are still dependent.

Two analyses, on LR (same base learner, controlled comparison):
  1. gap_k = recall_k(B) - recall_k(OvA) for B in {Softmax, OvO}, paired on the same unit:
     mean gap and Spearman correlation of gap_k with rho_k (descriptive).
  2. Per strategy, OLS slope of recall_k on log10(rho_k) with a cluster-bootstrap CI, plus the
     paired slope differences OvA - Softmax and OvA - OvO (same resamples), which test whether
     OvA's recall falls faster with rho_k.
Both are run for class_weight none (main comparison) and balanced (ablation A3).

    python -m experiments.rho_test        # also called by experiments.make_tables
"""
import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.eval.tables import load_results, write_table

LR = {"ova": "OvA", "ovo": "OvO", "softmax": "Softmax"}
N_BOOT = 2000
BOOT_SEED = 0
OVERLAPS = ("low", "medium", "high")
STAT_NAMES = ["OvA", "OvO", "Softmax", "OvA - Softmax", "OvA - OvO"]


def per_class(df):
    """One row per (dataset, seed, strategy, class k): recall averaged over the folds of the seed."""
    out = []
    for r in df.itertuples():
        pri = np.array(config.IMBALANCE_LEVELS[r.imbalance])
        for k, rec in enumerate(r.per_class_recall or []):
            out.append({"dataset": r.dataset, "overlap": r.overlap, "seed": r.seed, "fold": r.fold,
                        "strategy": r.strategy, "k": k, "rho": (1 - pri[k]) / pri[k],
                        "recall": rec})
    pc = pd.DataFrame(out)
    return (pc.groupby(["dataset", "overlap", "seed", "k", "rho", "strategy"])["recall"].mean()
              .reset_index())


def wide(pc):
    """Columns ova / ovo / softmax, one row per (dataset, overlap, seed, k, rho)."""
    return (pc.pivot_table(index=["dataset", "overlap", "seed", "k", "rho"], columns="strategy",
                           values="recall").reset_index())


def _slope(d, col):
    return np.polyfit(np.log10(d["rho"].to_numpy()), d[col].to_numpy(), 1)[0]


def _stats(d):
    """Slopes per strategy and paired slope differences, in STAT_NAMES order."""
    s = {c: _slope(d, c) for c in ("ova", "ovo", "softmax")}
    return [s["ova"], s["ovo"], s["softmax"], s["ova"] - s["softmax"], s["ova"] - s["ovo"]]


def cluster_bootstrap(w, rng, n_boot=N_BOOT):
    """Point estimates and 95% percentile CIs of _stats(), resampling whole (dataset, seed) units."""
    units = w[["dataset", "seed"]].drop_duplicates().to_numpy().tolist()
    parts = {tuple(u): w[(w["dataset"] == u[0]) & (w["seed"] == u[1])] for u in units}
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(units), len(units))
        boots.append(_stats(pd.concat([parts[tuple(units[i])] for i in pick])))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    return _stats(w), lo, hi, len(units)


def slope_rows(wides):
    """wides: {class_weight label: wide frame}. One RNG walks the (class_weight, overlap) groups in
    sorted order (balanced/high, balanced/low, ..., none/medium), so the CIs are reproducible."""
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for label in sorted(wides):
        w = wides[label]
        for ovl in sorted(OVERLAPS):
            d = w[w["overlap"] == ovl]
            est, lo, hi, n_units = cluster_bootstrap(d, rng)
            for name, e, a, b in zip(STAT_NAMES, est, lo, hi):
                rows.append({"class_weight": label, "overlap": ovl, "quantity": name,
                             "n_points": len(d), "n_units": n_units,
                             "slope_per_log10_rho": round(float(e), 3),
                             "ci95_cluster_bootstrap": f"[{a:.3f}, {b:.3f}]"})
    out = pd.DataFrame(rows)
    key = out["class_weight"].map({"none": 0, "balanced": 1}) * 10 + out["overlap"].map(
        {o: i for i, o in enumerate(OVERLAPS)})
    return out.assign(_k=key).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)


def gap_rows(w, label):
    rows = []
    for b in ("softmax", "ovo"):
        for ovl in ("all",) + OVERLAPS:
            d = w if ovl == "all" else w[w["overlap"] == ovl]
            gap = d[b] - d["ova"]
            rows.append({"class_weight": label, "comparison": f"{LR[b]} - OvA", "overlap": ovl,
                         "n_points": len(d), "mean_gap": round(gap.mean(), 4),
                         "spearman_r_descriptive": round(stats.spearmanr(d["rho"], gap).statistic, 3)})
    return rows


def h2_rho_tables(df):
    grid = df[(df["track"] == "1A1B_grid") & (df["learner"] == "lr")]
    sets = [("none", grid[(grid["ablation"] == "none")]),
            ("balanced", grid[(grid["ablation"] == "A3") & (grid["class_weight"] == "balanced")])]
    wides, gaps = {}, []
    for label, d in sets:
        if d.empty:
            print(f"rho test: no rows for class_weight {label}")
            continue
        w = wide(per_class(d))
        wides[label] = w
        gaps += gap_rows(w, label)
    if gaps:
        print(write_table(pd.DataFrame(gaps), "H2_rho_gap",
                          "H2: recall gap (B - OvA) per class vs rho_k, LR, synthetic grid "
                          "(fold-averaged, one point per cell x seed x class)"))
        print(write_table(slope_rows(wides), "H2_rho_slope",
                          "H2: per-class recall vs log10(rho_k), OLS slope per LR strategy and "
                          "paired slope differences, 95% CI from a cluster bootstrap over "
                          "(cell, seed) units"))


if __name__ == "__main__":
    h2_rho_tables(load_results())
