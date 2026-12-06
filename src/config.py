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

# From-scratch LR solver (proposal §3.6): batch GD, step 1/L, zero init.
LR_TOL = 1e-5              # stop when ||grad||_2 < LR_TOL
# T. Proposal said 5000; raised to 30000 on Dec 6 with Jasmit's approval (CLAUDE.md §9) because
# lambda = 1e2 runs needed up to ~27k iterations with step 1/L.
LR_MAX_ITER = 30000        # T
# Lambda grid (proposal Table 2 / Ablation A2). A2 also includes lambda = 0.
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2)
LAMBDA_GRID_A2 = (0.0,) + LAMBDA_GRID



# SVM benchmarks (proposal §3.7, Table 2). PROVISIONAL (Arya, Dec 6, needs team OK; CLAUDE.md §9):
# the proposal says "tune C and gamma by CV with a matched budget" but gives no grids.
# Linear SVMs: 7 C values, the same count as the 7-value LR lambda grid.
SVM_C_GRID = (1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3)
# RBF-SVM: gamma is given as a multiple of 1/d (sklearn's "auto" scale), so one grid fits every
# dataset width. 4 C x 3 gamma = 12 configs (budget is larger than LR's 7; see CLAUDE.md §9).
SVM_RBF_C_GRID = (1e-1, 1e0, 1e1, 1e2)
SVM_RBF_GAMMA_MULT = (0.1, 1.0, 10.0)
SVM_MAX_ITER = 20000       # liblinear cap for LinearSVC (hinge loss, dual solver)
SVM_TOL = 1e-4             # sklearn default tolerance for both libsvm and liblinear
# Model-selection score for every CV tuning (LR and SVM). PROVISIONAL: proposal does not name one;
# Macro-F1 because it is the headline metric under imbalance (§4.4).
TUNING_SCORE = "macro_f1"

# Track 1C fixed hyperparameters (timing only, no tuning). PROVISIONAL (CLAUDE.md §9).
SCALING_FIXED = {"lr_lambda": 1e-2, "svm_C": 1.0, "rbf_gamma_mult": 1.0}
SCALING_REPEATS = 3        # each fit/predict is timed this many times; the median is reported



# OvO pairwise coupling (proposal §3.4): stop when ||p_new - p_old||_1 < COUPLING_TOL.
COUPLING_TOL = 1e-6
# Implementation safeguard, not in the proposal: cap on coupling sweeps (logged in CLAUDE.md §9).
COUPLING_MAX_ITER = 1000
