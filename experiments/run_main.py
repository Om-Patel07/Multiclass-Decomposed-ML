"""Main comparison (proposal Tracks 1A/1B and 2; Monday checkpoint "all six models on every dataset").

Every model in the study, at its default setting (ablation = "none"):
    LR OvA (sum_norm), LR OvO (coupling), LR Softmax, Linear SVM OvA, Linear SVM OvO, RBF-SVM OvO
on the 9 synthetic grid cells and Dry Bean / Glass / Wine, 5 seeds, every outer fold.
class_weight = none (c_i = 1). Each model is tuned on the outer-train part only (tune_and_eval),
refit, and scored on the outer test. LR test probabilities go to results/proba/<run_id>/.

One job = (dataset, seed, outer fold, model). Rows are appended to the CSV as each job finishes,
so an interrupted run keeps its work. --resume skips jobs whose row already exists for the
current git commit (same code), so re-running the same command finishes what is left.

    python -m experiments.run_main --quick                  # smoke test -> results/results_quick.csv
    python -m experiments.run_main --jobs 10 --resume       # full run   -> results/results.csv
    python -m experiments.run_main --models lr:softmax --datasets wine glass
"""
import time

import pandas as pd
from joblib import Parallel, delayed

from experiments.common import (make_run_id, ALL_MODELS, apply_quick, base_parser, iter_jobs, results_path,
                                save_proba, short, tune_and_eval)
from src.results import append_rows, git_commit, new_run_id

KEY = ["dataset", "seed", "fold", "learner", "strategy"]


def run_one(name, seed, ds, sp, learner, strategy, run_id):
    track = "1A1B_grid" if name.startswith("syn_") else "2_real"
    t0 = time.perf_counter()
    row, proba, _, _ = tune_and_eval(name, seed, ds, sp, learner, strategy,
                                     extra={"run_id": run_id, "track": track, "ablation": "none"})
    save_proba(run_id, row, ds.y[sp.test], proba)
    return row, time.perf_counter() - t0


def done_keys(path, commit):
    """Keys of main-comparison rows already written by this exact code version."""
    if commit.endswith("-dirty") or commit == "unknown" or not path.exists():
        return set()
    df = pd.read_csv(path, usecols=KEY + ["ablation", "git_commit"], dtype=str)
    df = df[(df["ablation"] == "none") & (df["git_commit"] == commit)]
    return set(map(tuple, df[KEY].to_numpy()))


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", default=[f"{l}:{s}" for l, s in ALL_MODELS],
                   help="learner:strategy, e.g. lr:ova rbf_svm:ovo")
    p.add_argument("--resume", action="store_true",
                   help="skip jobs already in the CSV for the current (clean) git commit")
    args = apply_quick(p.parse_args(argv))
    models = [tuple(m.split(":")) for m in args.models]
    out = results_path(args)
    commit = git_commit()
    if commit.endswith("-dirty") and not (args.quick or args.dry_run):
        print(f"WARNING: git_commit {commit}: rows will not be report-grade (CLAUDE.md §12).")

    skip = done_keys(out, commit) if args.resume else set()
    jobs = [(n, s, ds, sp, l, st) for n, s, ds, sp in iter_jobs(args.datasets, args.seeds, args.folds)
            for l, st in models
            if (n, str(s), str(sp.fold), l, st) not in skip]
    run_id = make_run_id(args)
    print(f"run_id {run_id}  commit {commit}  jobs {len(jobs)}  (skipped {len(skip)} done)",
          flush=True)

    n_done, t_start = 0, time.perf_counter()
    results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
        delayed(run_one)(n, s, ds, sp, l, st, run_id) for n, s, ds, sp, l, st in jobs)
    for row, secs in results:
        n_done += 1
        if not args.dry_run:
            append_rows([row], path=out)
        print(f"[{n_done}/{len(jobs)} {time.perf_counter() - t_start:7.0f}s] {secs:6.1f}s "
              f"{short(row)}", flush=True)
    print(f"done: {n_done} rows {'(dry run)' if args.dry_run else f'-> {out}'}  run_id {run_id}")
    return run_id


if __name__ == "__main__":
    main()
