"""Ablation A2: regularization strength, lambda in {0, 1e-4, ..., 1e2} (proposal Table 3).

Questions: how sensitive are accuracy and ECE to lambda for each LR strategy? Is any strategy
ranking an artifact of tuning?
No tuning here: for every lambda in config.LAMBDA_GRID_A2 and every LR strategy (OvA sum_norm,
OvO coupling, Softmax), fit on the outer-train part and score on the outer test.
class_weight = none (default). Rows: ablation = "A2", hyperparams = {"lambda": ...}.
lambda = 0 on (near-)separable data has no finite minimizer: those runs hit T = config.LR_MAX_ITER
and are kept with converged = False (CLAUDE.md §9, §12).

    python -m experiments.ablation_a2_lambda --quick
    python -m experiments.ablation_a2_lambda --jobs 10
"""
from joblib import Parallel, delayed

from experiments.common import (done_rows, make_run_id, LR_MODELS, apply_quick, base_parser, iter_jobs, results_path,
                                save_proba, short, tune_and_eval)
from src import config
from src.results import append_rows, new_run_id


def run_job(name, seed, ds, sp, strategy, lam, run_id, save=True):
    track = "1A1B_grid" if name.startswith("syn_") else "2_real"
    row, proba, _, _ = tune_and_eval(name, seed, ds, sp, "lr", strategy, tuned={"lam": lam},
                                     extra={"run_id": run_id, "track": track, "ablation": "A2"})
    row["hyperparams"] = {"lambda": lam}
    if save:
        save_proba(run_id, row, ds.y[sp.test], proba)
    return row


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--lambdas", nargs="+", type=float, default=list(config.LAMBDA_GRID_A2))
    p.add_argument("--strategies", nargs="+", default=[s for _, s in LR_MODELS])
    args = apply_quick(p.parse_args(argv))
    run_id = make_run_id(args)
    print(f"run_id {run_id}", flush=True)
    out = results_path(args)
    jobs = [(n, s, ds, sp, st, lam) for n, s, ds, sp in iter_jobs(args.datasets, args.seeds, args.folds)
            for st in args.strategies for lam in args.lambdas]
    if args.resume:
        import json
        d = done_rows(out, "A2")
        skip = {(r.dataset, r.seed, r.fold, r.strategy, float(json.loads(r.hyperparams)["lambda"]))
                for r in d.itertuples()}
        jobs = [j for j in jobs if (j[0], str(j[1]), str(j[3].fold), j[4], float(j[5])) not in skip]
        print(f"skipped {len(skip)} done", flush=True)
    k = 0
    for row in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(run_job)(*j, run_id, not args.dry_run) for j in jobs):
        k += 1
        if not args.dry_run:
            append_rows([row], path=out)
        print(f"[{k}/{len(jobs)}] {short(row)}", flush=True)
    print(f"done: {k} rows {'(dry run)' if args.dry_run else f'-> {out}'}  run_id {run_id}")
    return run_id


if __name__ == "__main__":
    main()
