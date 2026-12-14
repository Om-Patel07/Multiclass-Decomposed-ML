"""2D decision-boundary figure (report F2; proposal §3.8, Table 2 "2D boundary visualization").

Data: make_2d(seed, overlap) - K = 3, x in R^2, balanced. Illustration only: no quantitative
claims are made from these plots (CLAUDE.md §3.8).
Hyperparameters: "fixed optimal hyperparameters from validation" = tuned by stratified 5-fold CV
on the training part (outer fold 0), then refit on that training part. Points shown are the
held-out test part. One panel per model:
    LR OvA (sum_norm) · LR OvO (vote) · LR OvO (coupling) · LR Softmax ·
    Linear SVM OvA · Linear SVM OvO · RBF-SVM OvO
OvO vote vs coupling is shown because ties / ambiguous regions are the point of this figure.

    python -m experiments.boundary_2d --overlap medium high
"""
import argparse

from experiments.common import model_factory
from src import config
from src.data import inner_kfold, kfold, make_2d, standardize
from src.eval import tune
from src.eval.plots import decision_boundaries
from src.models.svm import svm_grid
from src.eval.tuning import lr_grid

PANELS = [("LR OvA (sum-norm)", "lr", "ova", "sum_norm"),
          ("LR OvO (vote)", "lr", "ovo", "vote"),
          ("LR OvO (coupling)", "lr", "ovo", "coupling"),
          ("LR Softmax", "lr", "softmax", None),
          ("Linear SVM OvA", "linear_svm", "ova", None),
          ("Linear SVM OvO", "linear_svm", "ovo", None),
          ("RBF-SVM OvO", "rbf_svm", "ovo", None)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--overlap", nargs="+", default=["medium", "high"],
                   choices=list(config.OVERLAP_LEVELS))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for ovl in args.overlap:
        ds = make_2d(args.seed, ovl)
        sp = kfold(ds.y, args.seed)[0]
        folds = inner_kfold(ds.y, sp.train, args.seed, n_splits=config.N_OUTER_FOLDS)
        X_tr, X_te = standardize(ds.X[sp.train], ds.X[sp.test])
        fitted, tuned_cache = [], {}
        for title, learner, strategy, agg in PANELS:
            make = model_factory(learner, strategy, ds.K, aggregation=agg, seed=args.seed)
            key = (learner, strategy)   # vote and coupling share the same fitted pairwise LRs
            if key not in tuned_cache:
                grid = lr_grid() if learner == "lr" else svm_grid(learner)
                tuned_cache[key], _ = tune(make, grid, ds.X, ds.y, folds, ds.K)
            hp = tuned_cache[key]
            m = make(**hp).fit(X_tr, ds.y[sp.train])
            label = ", ".join(f"{k}={v:g}" for k, v in hp.items()).replace("lam", "λ")
            fitted.append((f"{title}\n{label}", m))
            print(ovl, title, hp)
        out = decision_boundaries(fitted, X_te, ds.y[sp.test], ds.K, f"F2_boundaries_2d_{ovl}",
                                  ncols=4)
        print("saved", out)


if __name__ == "__main__":
    main()