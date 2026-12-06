"""Build report tables from results/results.csv only (registry: docs/report_outline.md).

    T2  synthetic grid: Macro-F1 and BA per model x cell         (track 1A1B_grid, ablation none)
    T3  real data: Macro-F1, BA, log-loss, ECE per model x dataset (track 2_real, ablation none)
    T4  ablations A3 (none vs balanced) and A4 (OvA normalization)
    T5  timing vs K                                               (track 1C_scaling)
    W   paired Wilcoxon tests across seeds and grid cells (H1, H2)

Output: results/tables/<name>.{md,tex,csv}. T2/T3 need the main runs from the experiment
runner (Omkumar); missing tracks are skipped with a message.

    python -m experiments.make_tables
"""
import argparse
from pathlib import Path

import pandas as pd

from src import config
from src.eval.stats import wilcoxon_table
from src.eval.tables import load_results, model_label, summary_table, write_table


def add_model(df):
    df = df.copy()
    df["model"] = df.apply(model_label, axis=1)
    return df


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=config.RESULTS_CSV)
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args(argv)
    df = add_model(load_results(args.results, allow_dirty=args.allow_dirty))

    grid = df[(df["track"] == "1A1B_grid") & (df["ablation"] == "none")]
    if not grid.empty:
        for m in ("macro_f1", "balanced_acc"):
            print(write_table(summary_table(grid, ["imbalance", "overlap"], ["model"], m),
                              f"T2_grid_{m}", f"Synthetic grid, {m}, mean ± std over 5 seeds"))
    else:
        print("T2: no main grid rows yet (runner)")

    real = df[(df["track"] == "2_real") & (df["ablation"] == "none")]
    if not real.empty:
        for m in ("macro_f1", "balanced_acc", "log_loss", "ece"):
            d = real.dropna(subset=[m])
            if not d.empty:
                print(write_table(summary_table(d, ["dataset"], ["model"], m), f"T3_real_{m}",
                                  f"Real datasets, {m}, mean ± std over 5 seeds"))
    else:
        print("T3: no main real-data rows yet (runner)")

    a3 = df[df["ablation"] == "A3"]
    if not a3.empty:
        a3 = a3.copy()
        a3["min_recall"] = a3["per_class_recall"].apply(lambda r: min(r) if r else float("nan"))
        for m in ("macro_f1", "balanced_acc", "min_recall"):
            print(write_table(summary_table(a3, ["dataset"], ["model", "class_weight"], m),
                              f"T4_A3_{m}", f"A3 class weighting, {m}"))
        # H2: does balancing help OvA? paired over seeds, folds, cells
        rows = []
        for model, g in a3.groupby("model"):
            for m in ("macro_f1", "min_recall"):
                t = wilcoxon_table(g, m, "class_weight", [("balanced", "none")])
                t.insert(0, "model", model)
                rows.append(t)
        print(write_table(pd.concat(rows, ignore_index=True), "W_A3_balanced_vs_none",
                          "A3 paired Wilcoxon (balanced - none)"))

    a4 = df[(df["ablation"] == "A4") & (df["aggregation"] != "raw")]
    if not a4.empty:
        for m in ("log_loss", "ece"):
            print(write_table(summary_table(a4, ["dataset"], ["class_weight", "aggregation"], m),
                              f"T4_A4_{m}", f"A4 OvA normalization, {m}"))
        print(write_table(wilcoxon_table(a4[a4["class_weight"] == "none"], "ece", "aggregation",
                                         [("softmax_logits", "sum_norm")]),
                          "W_A4_ece", "A4 paired Wilcoxon on ECE"))

    sc = df[df["track"] == "1C_scaling"]
    if not sc.empty:
        sc = sc[sc["run_id"] == sorted(sc["run_id"].unique())[-1]]
        for m in ("train_time_s", "infer_time_s"):
            print(write_table(summary_table(sc, ["K"], ["model"], m, fmt="{:.4f}"),
                              f"T5_scaling_{m}", f"Track 1C, {m}, median of repeats, mean ± std over seeds"))

    # H1 / H2 on the main grid: Softmax vs OvA and OvO (LR), paired across seeds, folds, cells
    lr = grid[grid["learner"] == "lr"] if not grid.empty else grid
    if not lr.empty:
        lr = lr[lr["aggregation"].isin(["", "sum_norm", "coupling"])]
        out = [wilcoxon_table(lr, m, "strategy", [("ova", "softmax"), ("ovo", "softmax"),
                                                   ("ova", "ovo")])
               for m in ("macro_f1", "ece", "log_loss")]
        print(write_table(pd.concat(out, ignore_index=True), "W_grid_lr_strategies",
                          "Main grid, LR strategies, paired Wilcoxon (a - b)"))


if __name__ == "__main__":
    main()