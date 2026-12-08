"""Ablation A3: class weighting, c_i = 1 vs balanced c_i (proposal Table 3, H2).

Question: how much of OvA's imbalance penalty is removed by reweighting?
For every dataset x seed x outer fold and every model in the comparison
(LR OvA / OvO / Softmax, Linear SVM OvA / OvO, RBF-SVM OvO), train twice:
    class_weight = none       c_i = 1
    class_weight = balanced   LR Softmax: c_i = N / (K N_{y_i});  OvA/OvO sub-problems and all
                              SVMs: c_i = N' / (2 N'_{y_i}) inside each binary sub-problem.
Each variant is tuned separately on the outer-train part (same grid, same folds).
Everything else stays at its default (OvA sum_norm, OvO coupling).

One job = (dataset, seed, outer fold, model, class_weight). Rows are appended to the CSV as each
job finishes, so an interrupted run keeps its work; --resume skips jobs whose row already exists.

Rows: ablation = "A3", track = "1A1B_grid" or "2_real". LR test probabilities are saved under
results/proba/<run_id>/ for the reliability diagrams.

    python -m experiments.ablation_a3_class_weight --quick          # smoke test
    python -m experiments.ablation_a3_class_weight --jobs 8         # full run
    python -m experiments.ablation_a3_class_weight --resume --jobs 4
    python -m experiments.ablation_a3_class_weight --datasets syn_severe_high glass --models lr:ova
"""
from joblib import Parallel, delayed

from experiments.common import (done_rows, make_run_id, ALL_MODELS, apply_quick, base_parser,
                                iter_jobs, results_path, save_proba, short, tune_and_eval)
from src.results import append_rows

CLASS_WEIGHTS = (None, "balanced")


def run_job(name, seed, ds, sp, learner, strategy, cw, run_id):
    track = "1A1B_grid" if name.startswith("syn_") else "2_real"
    row, proba, _, _ = tune_and_eval(name, seed, ds, sp, learner, strategy, class_weight=cw,
                                     extra={"run_id": run_id, "track": track, "ablation": "A3"})
    save_proba(run_id, row, ds.y[sp.test], proba)
    return row


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", default=[f"{l}:{s}" for l, s in ALL_MODELS],
                   help="learner:strategy, e.g. lr:ova rbf_svm:ovo")
    args = apply_quick(p.parse_args(argv))
    models = [tuple(m.split(":")) for m in args.models]
    run_id = make_run_id(args)
    out = results_path(args)
    jobs = [(n, s, ds, sp, l, st, cw) for n, s, ds, sp in iter_jobs(args.datasets, args.seeds, args.folds)
            for l, st in models for cw in CLASS_WEIGHTS]
    skip = set()
    if args.resume:
        d = done_rows(out, "A3")
        skip = {(r.dataset, r.seed, r.fold, r.learner, r.strategy, r.class_weight)
                for r in d.itertuples()}
        jobs = [j for j in jobs
                if (j[0], str(j[1]), str(j[3].fold), j[4], j[5], j[6] or "none") not in skip]
    print(f"run_id {run_id}  jobs {len(jobs)}  (skipped {len(skip)} done)", flush=True)
    k = 0
    for row in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(run_job)(*j, run_id) for j in jobs):
        k += 1
        if not args.dry_run:
            append_rows([row], path=out)
        print(f"[{k}/{len(jobs)}] {short(row)}", flush=True)
    print(f"done: {k} rows {'(dry run)' if args.dry_run else f'-> {out}'}  run_id {run_id}")
    return run_id


if __name__ == "__main__":
    main()
