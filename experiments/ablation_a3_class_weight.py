"""Ablation A3: class weighting, c_i = 1 vs balanced c_i (proposal Table 3, H2).

Question: how much of OvA's imbalance penalty is removed by reweighting?
For every dataset x seed x outer fold and every model in the comparison
(LR OvA / OvO / Softmax, Linear SVM OvA / OvO, RBF-SVM OvO), train twice:
    class_weight = none       c_i = 1
    class_weight = balanced   LR Softmax: c_i = N / (K N_{y_i});  OvA/OvO sub-problems and all
                              SVMs: c_i = N' / (2 N'_{y_i}) inside each binary sub-problem.
Each variant is tuned separately on the outer-train part (same grid, same folds).
Everything else stays at its default (OvA sum_norm, OvO coupling).

Rows: ablation = "A3", track = "1A1B_grid" or "2_real". LR test probabilities are saved under
results/proba/<run_id>/ for the reliability diagrams.

    python -m experiments.ablation_a3_class_weight --quick          # smoke test
    python -m experiments.ablation_a3_class_weight --jobs 8         # full run
    python -m experiments.ablation_a3_class_weight --datasets syn_severe_high glass --models lr:ova
"""
from joblib import Parallel, delayed

from experiments.common import (make_run_id, ALL_MODELS, apply_quick, base_parser, iter_jobs, results_path,
                                save_proba, short, tune_and_eval)
from src.results import append_rows, new_run_id


def run_job(name, seed, ds, sp, models, run_id):
    rows = []
    track = "1A1B_grid" if name.startswith("syn_") else "2_real"
    for learner, strategy in models:
        for cw in (None, "balanced"):
            row, proba, _, _ = tune_and_eval(name, seed, ds, sp, learner, strategy, class_weight=cw,
                                             extra={"run_id": run_id, "track": track,
                                                    "ablation": "A3"})
            save_proba(run_id, row, ds.y[sp.test], proba)
            rows.append(row)
    return rows


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", default=[f"{l}:{s}" for l, s in ALL_MODELS],
                   help="learner:strategy, e.g. lr:ova rbf_svm:ovo")
    args = apply_quick(p.parse_args(argv))
    models = [tuple(m.split(":")) for m in args.models]
    run_id = make_run_id(args)
    print(f"run_id {run_id}")
    batches = Parallel(n_jobs=args.jobs, verbose=5 if args.jobs > 1 else 0)(
        delayed(run_job)(n, s, ds, sp, models, run_id)
        for n, s, ds, sp in iter_jobs(args.datasets, args.seeds, args.folds))
    rows = [r for b in batches for r in b]
    for r in rows:
        print(short(r))
    if not args.dry_run:
        append_rows(rows, path=results_path(args))
        print(f"wrote {len(rows)} rows to {results_path(args)}")
    return run_id


if __name__ == "__main__":
    main()