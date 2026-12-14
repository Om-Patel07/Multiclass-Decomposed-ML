"""Cross-validated hyperparameter selection (proposal Table 2, CLAUDE.md §5).

One routine for every learner so the tuning procedure is matched between LR (lambda) and
SVM (C, gamma): same folds, same score (config.TUNING_SCORE), standardization fit on each
inner-train fold only. Test data never enters this function: pass it training indices only.

    grid  = svm_grid("rbf_svm")                         # list of dicts
    best, table = tune(lambda **hp: RBFSVMOvO(**hp, seed=s), grid, X, y, folds, K)
    model = RBFSVMOvO(**best, seed=s)

`folds` is a list of src.data.Split whose indices index X/y:
    Glass, Wine: inner_kfold(y, outer.train, seed)        (inner 3-fold on outer-train)
    synthetic:   inner_kfold(y, outer.train, seed, n_splits=config.N_OUTER_FOLDS)
    Dry Bean:    [Split(fold=0, train=s.train, test=s.val)]   (the 15% validation part)
"""
import numpy as np

from src import config
from src.eval.evaluate import fit_predict
from src.eval.metrics import balanced_accuracy, macro_f1

_SCORERS = {"macro_f1": macro_f1, "balanced_acc": balanced_accuracy}


def tune(make_model, grid, X, y, folds, K: int, score: str = config.TUNING_SCORE,
         sample_weight=None):
    """Return (best_params, table). table = list of {params, mean, std, scores} in grid order.
    Ties keep the first config in grid order (grids are listed from strongest regularization)."""
    scorer = _SCORERS[score]
    table = []
    for params in grid:
        scores = []
        for f in folds:
            sw = None if sample_weight is None else np.asarray(sample_weight)[f.train]
            y_pred, _, _, _ = fit_predict(make_model(**params), X[f.train], y[f.train],
                                          X[f.test], sw, want_proba=False)
            scores.append(scorer(y[f.test], y_pred, K))
        table.append({"params": params, "mean": float(np.mean(scores)),
                      "std": float(np.std(scores)), "scores": scores})
    best = max(range(len(table)), key=lambda i: (table[i]["mean"], -i))
    return dict(table[best]["params"]), table


def lr_grid():
    """LR lambda grid (config.LAMBDA_GRID), listed largest lambda first so ties pick more regularization."""
    return [{"lam": lam} for lam in sorted(config.LAMBDA_GRID, reverse=True)]