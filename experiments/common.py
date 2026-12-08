"""Shared plumbing for Arya's experiment scripts (A3, A4, K-scaling, 2D boundaries).

- model_factory(learner, strategy, K, ...) builds any LR or SVM model with the shared interface.
- grid_for(learner) gives the matched tuning grid (LR lambda, SVM C / gamma).
- iter_jobs(...) yields one job per (dataset, seed, outer fold), with leakage-free tuning folds.
- tune_and_eval(...) tunes on the outer-train part only, refits, evaluates on the outer test.
- save_proba(...) stores test-fold probabilities for reliability diagrams (results/proba/).

Tuning folds per dataset (proposal Table 2):
    synthetic grid   5-fold stratified CV inside each outer-train set
    Glass, Wine      inner stratified 3-fold inside each outer-train set
    Dry Bean         the 15% validation split
"""
import argparse
import json

import numpy as np

from src import config
from src.data import Split, inner_kfold, load, make_grid_cell, splits_for
from src.eval import evaluate_split, lr_grid, tune
from src.results import new_run_id
from src.models import (SVM_MODELS, OvALogisticRegression, OvOLogisticRegression, RBFSVMOvA,
                        SoftmaxLogisticRegression, svm_grid)

PROBA_DIR = config.RESULTS_DIR / "proba"
GRID_CELLS = [f"syn_{i}_{o}" for i in config.IMBALANCE_LEVELS for o in config.OVERLAP_LEVELS]
REAL = ["dry_bean", "glass", "wine"]

# (learner, strategy) pairs in the accuracy comparison. RBF OvA is timing-only (scaling_k.py).
LR_MODELS = [("lr", "ova"), ("lr", "ovo"), ("lr", "softmax")]
ALL_MODELS = LR_MODELS + list(SVM_MODELS)


def model_factory(learner, strategy, K, class_weight=None, aggregation=None, seed=0):
    """Return make(**hyperparams) -> unfitted model."""
    if learner == "lr":
        if strategy == "ova":
            return lambda lam: OvALogisticRegression(lam, class_weight, aggregation or "sum_norm",
                                                     n_classes=K)
        if strategy == "ovo":
            return lambda lam: OvOLogisticRegression(lam, class_weight, aggregation or "coupling",
                                                     n_classes=K)
        if strategy == "softmax":
            return lambda lam: SoftmaxLogisticRegression(lam, class_weight, n_classes=K)
    if (learner, strategy) == ("rbf_svm", "ova"):
        cls = RBFSVMOvA
    else:
        cls = SVM_MODELS[(learner, strategy)]
    return lambda **hp: cls(**hp, class_weight=class_weight, n_classes=K, seed=seed)


def grid_for(learner):
    return lr_grid() if learner == "lr" else svm_grid(learner)


def default_aggregation(learner, strategy):
    if learner != "lr":
        return ""
    return {"ova": "sum_norm", "ovo": "coupling", "softmax": ""}[strategy]


def load_dataset(name, seed):
    """Dataset object for a grid-cell name or a UCI name."""
    if name.startswith("syn_") and name in GRID_CELLS:
        _, imb, ovl = name.split("_")
        return make_grid_cell(imb, ovl, seed)
    if name in REAL:
        return load(name)
    raise ValueError(f"unknown dataset {name!r}")


def tuning_folds(name, y, outer: Split, seed):
    if name == "dry_bean":
        return [Split(fold=0, train=outer.train, test=outer.val)]
    n = config.N_OUTER_FOLDS if name.startswith("syn_") else config.N_INNER_FOLDS
    return inner_kfold(y, outer.train, seed, n_splits=n)


def iter_jobs(datasets, seeds, folds=None):
    """Yield (name, seed, ds, outer_split). folds: optional list of fold ids to keep (quick runs)."""
    cache = {}
    for name in datasets:
        for seed in seeds:
            key = (name, seed if name.startswith("syn_") else None)
            if key not in cache:
                cache[key] = load_dataset(name, seed)
            ds = cache[key]
            for sp in splits_for(name, ds.y, seed):
                if folds is None or sp.fold in folds:
                    yield name, seed, ds, sp


def dataset_columns(ds):
    meta = ds.meta or {}
    return {"dataset": ds.name, "imbalance": meta.get("imbalance", ""),
            "overlap": meta.get("overlap", "")}


def tune_and_eval(name, seed, ds, sp, learner, strategy, class_weight=None, aggregation=None,
                  extra=None, tuned=None):
    """Tune on outer-train (unless `tuned` hyperparams are given), refit on outer-train, evaluate
    on outer test. Returns (row, proba, fitted_model, best_hp)."""
    K = ds.K
    make = model_factory(learner, strategy, K, class_weight, aggregation, seed)
    if tuned is None:
        folds = tuning_folds(name, ds.y, sp, seed)
        tuned, _ = tune(make, grid_for(learner), ds.X, ds.y, folds, K)
    model = make(**tuned)
    row_extra = {**dataset_columns(ds), "learner": learner, "strategy": strategy,
                 "aggregation": aggregation if aggregation is not None
                 else default_aggregation(learner, strategy),
                 "class_weight": class_weight or "none",
                 "seed": seed, **(extra or {})}
    row, proba = evaluate_split(model, ds.X, ds.y, sp, K, extra=row_extra)
    # after fit, so the RBF row records the resolved gamma = gamma_mult / d
    row["hyperparams"] = (model.hyperparams() if hasattr(model, "hyperparams")
                          else {"lambda": tuned["lam"]})
    return row, proba, model, tuned


def done_rows(path, ablation):
    """Rows of `ablation` already in the CSV from clean (non -dirty) commits, for --resume.
    The commit is not matched: resume is for code that did not change between runs; log the
    run_ids of both parts in docs/research_log.md."""
    import pandas as pd
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df[(df["ablation"] == ablation) & ~df["git_commit"].str.endswith("-dirty")
              & (df["git_commit"] != "unknown")]


def make_run_id(args):
    """Dry runs get a "dryrun-" id so save_proba writes nothing for them."""
    return ("dryrun-" if args.dry_run else "") + new_run_id()


def save_proba(run_id, row, y_true, proba):
    """results/proba/<run_id>/<dataset>__<learner>_<strategy>_<agg>_<cw>__s<seed>_f<fold>.npz"""
    if proba is None or run_id.startswith("dryrun-"):
        return None
    d = PROBA_DIR / run_id
    d.mkdir(parents=True, exist_ok=True)
    agg = row.get("aggregation") or "-"
    f = d / (f"{row['dataset']}__{row['learner']}_{row['strategy']}_{agg}_{row['class_weight']}"
             f"__s{row['seed']}_f{row['fold']}.npz")
    np.savez_compressed(f, y_true=y_true, proba=proba)
    return f


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--datasets", nargs="+", default=None,
                   help="grid cells (syn_<imb>_<ovl>) and/or dry_bean glass wine (default: all)")
    p.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    p.add_argument("--folds", nargs="+", type=int, default=None, help="keep only these outer folds")
    p.add_argument("--jobs", type=int, default=1, help="parallel jobs over (dataset, seed, fold)")
    p.add_argument("--quick", action="store_true",
                   help="smoke test: seed 0, fold 0, 2 grid cells + wine. Rows go to "
                        "results/results_quick.csv, never the main CSV")
    p.add_argument("--dry-run", action="store_true", help="print rows, write nothing")
    p.add_argument("--resume", action="store_true",
                   help="skip jobs whose rows are already in the CSV (clean commits)")
    return p


def apply_quick(args):
    if args.quick:
        args.seeds, args.folds = [0], [0]
        if args.datasets is None:
            args.datasets = ["syn_balanced_low", "syn_severe_high", "wine"]
    if args.datasets is None:
        args.datasets = GRID_CELLS + REAL
    return args


def results_path(args):
    return config.RESULTS_DIR / "results_quick.csv" if args.quick else config.RESULTS_CSV


def short(row):
    hp = row.get("hyperparams")
    return (f"{row['dataset']:<20} s{row['seed']} f{row['fold']} {row['learner']:<10} "
            f"{row['strategy']:<7} {row.get('aggregation') or '-':<14} cw={row['class_weight']:<8} "
            f"F1={row['macro_f1']:.3f} BA={row['balanced_acc']:.3f} "
            f"ECE={row.get('ece', float('nan')):.3f} hp={json.dumps(hp)}")
