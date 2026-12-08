"""Ablation A1: OvO aggregation, majority voting vs normalized votes vs pairwise coupling (proposal Table 3, H1).

Question: does coupling recover calibrated probabilities from pairwise classifiers?
    vote       majority vote, ties broken by summed r_ij; labels only -> classification metrics,
               log_loss / ece left empty (votes are not a probability model)
    norm_vote  same labels as vote; probabilities p_i = 2 v_i / (K(K-1)) -> log_loss / ece.
               A true class with zero votes gets p = 0; log_loss clips it at 1e-15 (metrics.EPS),
               so a large log_loss here is a real property of vote counts, not a bug.
    coupling   Hastie & Tibshirani pairwise coupling (default); predict = argmax p
All three read the SAME fitted pairwise weights: OvO-LR is tuned (default aggregation, coupling)
and fitted once per (dataset, seed, fold), so only the aggregation rule differs. train_time_s is
the shared fit time, repeated on the three rows; infer_time_s is per aggregation.
class_weight = none (default). Rows: ablation = "A1".

    python -m experiments.ablation_a1_ovo_agg --quick
    python -m experiments.ablation_a1_ovo_agg --jobs 10
"""
import time

from joblib import Parallel, delayed

from experiments.common import (done_rows, make_run_id, apply_quick, base_parser, iter_jobs, results_path, save_proba,
                                short, tune_and_eval)
from src.data import standardize
from src.eval.metrics import calibration_metrics, classification_metrics
from src.results import append_rows, new_run_id

AGGS = ("vote", "norm_vote", "coupling")


def run_job(name, seed, ds, sp, run_id, save=True):
    track = "1A1B_grid" if name.startswith("syn_") else "2_real"
    _, X_te = standardize(ds.X[sp.train], ds.X[sp.test])
    y_te = ds.y[sp.test]
    base, base_proba, model, _ = tune_and_eval(
        name, seed, ds, sp, "lr", "ovo", aggregation="coupling",
        extra={"run_id": run_id, "track": track, "ablation": "A1"})
    rows = []
    for agg in AGGS:
        if agg == "coupling":
            row, proba = dict(base), base_proba
        else:
            row = {k: v for k, v in base.items() if k not in ("log_loss", "ece")}
            row["aggregation"] = agg
            model.aggregation = agg
            t0 = time.perf_counter()
            y_pred = model.predict(X_te)
            proba = model.predict_proba(X_te) if agg == "norm_vote" else None
            row["infer_time_s"] = time.perf_counter() - t0
            row.update(classification_metrics(y_te, y_pred, ds.K))
            if proba is not None:
                row.update(calibration_metrics(y_te, proba))
        if save:
            save_proba(run_id, row, y_te, proba)
        rows.append(row)
    return rows


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    args = apply_quick(p.parse_args(argv))
    run_id = make_run_id(args)
    print(f"run_id {run_id}", flush=True)
    out = results_path(args)
    skip = set()
    if args.resume:
        d = done_rows(out, "A1")
        if len(d):
            c = d.groupby(["dataset", "seed", "fold"])["aggregation"].nunique()
            skip = set(c[c == len(AGGS)].index)
    jobs = [j for j in iter_jobs(args.datasets, args.seeds, args.folds)
            if (j[0], str(j[1]), str(j[3].fold)) not in skip]
    print(f"jobs {len(jobs)}  (skipped {len(skip)} done)", flush=True)
    n = 0
    for batch in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(run_job)(nm, s, ds, sp, run_id, not args.dry_run)
            for nm, s, ds, sp in jobs):
        if not args.dry_run:
            append_rows(batch, path=out)
        for r in batch:
            n += 1
            print(short(r), flush=True)
    print(f"done: {n} rows {'(dry run)' if args.dry_run else f'-> {out}'}  run_id {run_id}")
    return run_id


if __name__ == "__main__":
    main()
