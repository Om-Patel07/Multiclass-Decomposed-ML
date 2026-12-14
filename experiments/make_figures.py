"""Build report figures from saved results only (results/results.csv, results/proba/).

    F3  reliability diagrams: OvA (sum_norm) / OvO (coupling) / Softmax, LR, class_weight none,
        test probabilities pooled over seeds and folds of one run, one row of panels per dataset
    F4  per-class recall vs rho_k on the synthetic grid (A3 rows: filled = none, hollow = balanced)
    F5  train time and inference latency vs K (track 1C)
    A3  Macro-F1 / minority recall bars, none vs balanced, per dataset (OvA-LR, Softmax-LR, ...)
    A4  ECE and log-loss bars per OvA normalization

    python -m experiments.make_figures                       # latest run of each kind
    python -m experiments.make_figures --proba-run <run_id> --results results/results_quick.csv
F2 (2D boundaries) is drawn by experiments/boundary_2d.py because it needs fitted models.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.common import PROBA_DIR
from src import config
from src.eval.plots import ablation_bars, recall_vs_rho, reliability_grid, time_vs_k
from src.eval.tables import load_results


def latest_run(df, **filters):
    d = df
    for k, v in filters.items():
        d = d[d[k] == v]
    return None if d.empty else sorted(d["run_id"].unique())[-1]


def fig_reliability(run_id, datasets):
    files = list((PROBA_DIR / run_id).glob("*.npz"))
    if not files:
        print(f"F3: no probabilities under {PROBA_DIR / run_id}")
        return
    wanted = [("lr_ova_sum_norm", "ova", "OvA-LR (sum-norm)"),
              ("lr_ovo_coupling", "ovo", "OvO-LR (coupling)"),
              ("lr_softmax_-", "softmax", "Softmax-LR")]
    for ds in datasets:
        entries = []
        for tag, strat, title in wanted:
            fs = [f for f in files if f.name.startswith(f"{ds}__{tag}_none__")]
            if not fs:
                continue
            Z = [np.load(f) for f in fs]
            entries.append((f"{ds}\n{title}", np.concatenate([z["y_true"] for z in Z]),
                            np.concatenate([z["proba"] for z in Z]), strat))
        if entries:
            print("saved", reliability_grid(entries, f"F3_reliability_{ds}", ncols=3))


def fig_recall_vs_rho(df):
    d = df[(df["ablation"] == "A3") & (df["track"] == "1A1B_grid") & (df["learner"] == "lr")]
    if d.empty:
        print("F4: no A3 grid rows")
        return
    pts = []
    for _, r in d.iterrows():
        priors = np.array(config.IMBALANCE_LEVELS[r["imbalance"]])
        rho = (1 - priors) / priors        # rho_k from the generating priors (proposal §3.3)
        for k, rec in enumerate(r["per_class_recall"] or []):
            pts.append({"rho": rho[k], "recall": rec, "strategy": r["strategy"],
                        "class_weight": r["class_weight"], "overlap": r["overlap"]})
    pts = pd.DataFrame(pts)
    print("saved", recall_vs_rho(pts, "F4_recall_vs_rho"))
    for ovl, g in pts.groupby("overlap"):
        print("saved", recall_vs_rho(g, f"F4_recall_vs_rho_{ovl}",
                                     title=f"Per-class recall vs ρ_k ({ovl} overlap)"))


def fig_scaling(df):
    d = df[df["track"] == "1C_scaling"]
    if d.empty:
        print("F5: no 1C_scaling rows")
        return
    # a resumed timing run spans several run_ids: keep the newest row per (K, seed, model)
    d = d.sort_values("run_id").drop_duplicates(["K", "seed", "learner", "strategy"], keep="last")
    print("saved", time_vs_k(d, "F5_train_time_vs_K", "train_time_s", "Training time vs K"))
    print("saved", time_vs_k(d, "F5_infer_time_vs_K", "infer_time_s", "Inference latency vs K"))
    for learner, g in d.groupby("learner"):
        time_vs_k(g, f"F5_train_time_vs_K_{learner}", "train_time_s", f"Training time vs K ({learner})")


def fig_ablations(df):
    a3 = df[df["ablation"] == "A3"]
    if not a3.empty:
        for (learner, strat), g in a3.groupby(["learner", "strategy"]):
            g = g.copy()
            g["min_recall"] = g["per_class_recall"].apply(lambda r: min(r) if r else np.nan)
            for metric in ("macro_f1", "min_recall"):
                ablation_bars(g, metric, "class_weight", "dataset", f"A3_{metric}_{learner}_{strat}",
                              f"A3 class weighting · {learner} {strat}")
        print("saved A3 bars")
    a4 = df[(df["ablation"] == "A4") & (df["aggregation"] != "raw")]
    if not a4.empty:
        for metric in ("ece", "log_loss"):
            ablation_bars(a4[a4["class_weight"] == "none"], metric, "aggregation", "dataset",
                          f"A4_{metric}", f"A4 OvA normalization · {metric}")
        print("saved A4 bars")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=config.RESULTS_CSV)
    p.add_argument("--proba-run", "--a3-run", dest="proba_run", default=None,
                   help="run_id whose probabilities feed F3 (default: latest main-comparison run)")
    p.add_argument("--reliability-datasets", nargs="+",
                   default=["syn_balanced_low", "syn_balanced_high", "syn_severe_high",
                            "dry_bean", "glass", "wine"])
    p.add_argument("--allow-dirty", action="store_true",
                   help="include rows from '-dirty' commits (drafts only, not report-grade)")
    args = p.parse_args(argv)
    df = load_results(args.results, allow_dirty=args.allow_dirty)
    # F3 uses the main comparison (class_weight none, default aggregation), which is one run_id
    main_rows = df[(df["ablation"] == "none") & (df["track"] != "1C_scaling")]
    run = args.proba_run or (sorted(main_rows["run_id"].unique())[-1] if len(main_rows) else None)
    if run:
        fig_reliability(run, args.reliability_datasets)
    fig_recall_vs_rho(df)
    fig_scaling(df)
    fig_ablations(df)


if __name__ == "__main__":
    main()