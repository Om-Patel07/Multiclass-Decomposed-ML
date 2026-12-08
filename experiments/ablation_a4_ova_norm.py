"""Ablation A4: OvA score normalization (proposal §3.3, Table 3).

Question: which normalization gives the best-calibrated OvA-LR probabilities?
    raw             s_k = sigmoid(w_k^T x); argmax only, not a distribution -> classification
                    metrics only, log_loss / ece left empty
    sum_norm        s_k / sum_j s_j                    (default)
    softmax_logits  softmax(w_k^T x)
predict is argmax_k w_k^T x for all three, so A4 changes probabilities only. The OvA-LR model is
therefore tuned and fitted ONCE per (dataset, seed, fold, class_weight) and the three
normalizations are read off the same fitted weights; this removes fit noise from the comparison.
train_time_s is the shared fit time, repeated on the three rows.

Runs with class_weight none (default) and, with --both-weights, also balanced.

    python -m experiments.ablation_a4_ova_norm --quick
    python -m experiments.ablation_a4_ova_norm --jobs 8
"""
import time

from joblib import Parallel, delayed

from experiments.common import (make_run_id, apply_quick, base_parser, iter_jobs, results_path, save_proba,
                                short, tune_and_eval)
from src.data import standardize
from src.eval.metrics import calibration_metrics
from src.results import append_rows, new_run_id

AGGS = ("raw", "sum_norm", "softmax_logits")


def run_job(name, seed, ds, sp, weights, run_id):
    rows = []
    track = "1A1B_grid" if name.startswith("syn_") else "2_real"
    _, X_te = standardize(ds.X[sp.train], ds.X[sp.test])
    y_te = ds.y[sp.test]
    for cw in weights:
        # one tune + fit with the default aggregation; predictions are identical across AGGS
        base, _, model, _ = tune_and_eval(name, seed, ds, sp, "lr", "ova", class_weight=cw,
                                          aggregation="sum_norm",
                                          extra={"run_id": run_id, "track": track,
                                                 "ablation": "A4"})
        for agg in AGGS:
            row = {k: v for k, v in base.items() if k not in ("log_loss", "ece")}
            row["aggregation"] = agg
            if agg == "raw":
                proba = None
            else:
                model.aggregation = agg
                t0 = time.perf_counter()
                model.predict(X_te)
                proba = model.predict_proba(X_te)
                row["infer_time_s"] = time.perf_counter() - t0
                row.update(calibration_metrics(y_te, proba))
            save_proba(run_id, row, y_te, proba)
            rows.append(row)
    return rows


def main(argv=None):
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--both-weights", action="store_true",
                   help="also run class_weight=balanced")
    args = apply_quick(p.parse_args(argv))
    weights = (None, "balanced") if args.both_weights else (None,)
    run_id = make_run_id(args)
    print(f"run_id {run_id}")
    batches = Parallel(n_jobs=args.jobs, verbose=5 if args.jobs > 1 else 0)(
        delayed(run_job)(n, s, ds, sp, weights, run_id)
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