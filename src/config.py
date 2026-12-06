"""Shared constants. Single place for every value the experiments depend on.

Values marked PROVISIONAL are not fixed by the proposal; they are logged in CLAUDE.md §9
and need team confirmation before the Monday runs.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RESULTS_CSV = RESULTS_DIR / "results.csv"

# PROVISIONAL: the 5 seeds (proposal: "5 seeds", values unspecified).
SEEDS = (0, 1, 2, 3, 4)

# UCI ML Repository ids (proposal §4.1).
UCI_IDS = {"dry_bean": 602, "glass": 42, "wine": 109}

# Splits (proposal Table 2).
N_OUTER_FOLDS = 5          # Glass, Wine outer CV; synthetic CV
N_INNER_FOLDS = 3          # Glass, Wine inner tuning CV
DRY_BEAN_SPLIT = (0.70, 0.15, 0.15)  # train / val / test, stratified

# Synthetic main grid (proposal §4.1, Table 2).
SYN_K = 4
SYN_D = 10
SYN_N = 2000
SYN_SIGMA = 1.0
IMBALANCE_LEVELS = {
    "balanced": (0.25, 0.25, 0.25, 0.25),
    "moderate": (0.50, 0.25, 0.15, 0.10),
    "severe": (0.75, 0.15, 0.07, 0.03),
}
# PROVISIONAL: Delta_mu / sigma per overlap level (proposal gives only Low/Medium/High).
# Pairwise Bayes error between two equal-prior classes = Phi(-ratio/2): ~2.3%, ~16%, ~31%.
OVERLAP_LEVELS = {"low": 4.0, "medium": 2.0, "high": 1.0}

# 2D boundary set (proposal: K=3, x in R^2). PROVISIONAL: N.
SYN2D_K = 3
SYN2D_D = 2
SYN2D_N = 2000

# K-scaling set (Track 1C): balanced, medium overlap. PROVISIONAL: N fixed at 2000,
# d = max(10, K-1) because a regular simplex with K vertices needs K-1 dimensions.
SCALING_KS = (3, 5, 7, 10, 15, 20)
SCALING_N = 2000
SCALING_OVERLAP = "medium"

# Metrics (proposal §4.4).
ECE_BINS = 15
