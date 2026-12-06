"""Track 1C: training and inference time vs number of classes K (proposal §4.2, H3).

Data: make_scaling(K, seed) for K in config.SCALING_KS = {3, 5, 7, 10, 15, 20}: balanced,
medium overlap, N = 2000, d = max(10, K-1). Split: outer fold 0 of the stratified 5-fold CV
(80% train / 20% test), standardized on train only.
Hyperparameters are FIXED (no tuning, Table 2): config.SCALING_FIXED.

Models: LR OvA / OvO / Softmax, Linear SVM OvA / OvO, RBF-SVM OvO, and RBF-SVM OvA
(timing only, needed to test "RBF OvO is cheaper to train than OvA"; pending team OK, CLAUDE.md §9).
Each fit + predict is repeated config.SCALING_REPEATS times; the row stores the MEDIAN train and
inference time. Metrics come from the last repeat (all repeats are deterministic).
Runs single-threaded (jobs=1) on purpose so timings are not distorted by contention; set
OMP_NUM_THREADS=1 / OPENBLAS_NUM_THREADS=1 for the NumPy LR timings to be comparable.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m experiments.scaling_k
    python -m experiments.scaling_k --quick       # K in {3, 5}, seed 0, 1 repeat
"""
import argparse
import statistics
from pathlib import Path

from experiments.common import model_factory, short
from src import config
from src.data import kfold, make_scaling
from src.eval import evaluate_split
from src.results import append_rows, new_run_id

MODELS = [("lr", "ova"), ("lr", "ovo"), ("lr", "softmax"),
          ("linear_svm", "ova"), ("linear_svm", "ovo"),
          ("rbf_svm", "ovo"), ("rbf_svm", "ova")]


def fixed_hp(learner):
    f = config.SCALING_FIXED
    if learner == "lr":
        return {"lam": f["lr_lambda"]}
    if learner == "linear_svm":
        return {"C": f["svm_C"]}
    return {"C": f["svm_C"], "gamma_mult": f["rbf_gamma_mult"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--Ks", nargs="+", type=int, default=list(config.SCALING_KS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    p.add_argument("--repeats", type=int, default=config.SCALING_REPEATS)
    p.add_argument("--models", nargs="+", default=[f"{l}:{s}" for l, s in MODELS])
    p.add_argument("--quick", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=None, help="results CSV (default results/results.csv)")
    args = p.parse_args(argv)
    if args.quick:
        args.Ks, args.seeds, args.repeats = [3, 5], [0], 1
    models = [tuple(m.split(":")) for m in args.models]
    out = args.out or (config.RESULTS_DIR / "results_quick.csv" if args.quick else config.RESULTS_CSV)
    run_id = new_run_id()
    print(f"run_id {run_id}")
    rows = []
    for K in args.Ks:
        for seed in args.seeds:
            ds = make_scaling(K, seed)
            sp = kfold(ds.y, seed)[0]
            for learner, strategy in models:
                hp = fixed_hp(learner)
                make = model_factory(learner, strategy, K, seed=seed)
                fits, infs = [], []
                for _ in range(args.repeats):
                    model = make(**hp)
                    row, _ = evaluate_split(model, ds.X, ds.y, sp, K, extra={
                        "run_id": run_id, "track": "1C_scaling", "ablation": "none",
                        "dataset": ds.name, "imbalance": "balanced",
                        "overlap": config.SCALING_OVERLAP, "learner": learner,
                        "strategy": strategy,
                        "aggregation": {"ova": "sum_norm", "ovo": "coupling"}.get(strategy, "")
                        if learner == "lr" else "",
                        "class_weight": "none",
                        "seed": seed})
                    row["hyperparams"] = ({"lambda": hp["lam"]} if learner == "lr"
                                          else model.hyperparams())
                    fits.append(row["train_time_s"])
                    infs.append(row["infer_time_s"])
                row["train_time_s"] = statistics.median(fits)
                row["infer_time_s"] = statistics.median(infs)
                rows.append(row)
                print(f"K={K:<3} {short(row)}  fit={row['train_time_s']:.3f}s "
                      f"inf={row['infer_time_s']:.4f}s")
    if not args.dry_run:
        append_rows(rows, path=out)
        print(f"wrote {len(rows)} rows to {out}")
    return run_id


if __name__ == "__main__":
    main()