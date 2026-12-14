"""Results tables (report T2, T3, T4) built from results/results.csv only (CLAUDE.md §12).

    df = load_results()
    t  = summary_table(df[df.track == "1A1B_grid"], rows=["dataset"], cols=["learner", "strategy"],
                       metric="macro_f1")
    write_table(t, "T2_grid_macro_f1")   # -> results/tables/T2_grid_macro_f1.{md,tex,csv}

Cells are "mean ± std" over seeds (and folds), as in proposal §4.4.
"""
import json

import pandas as pd

from src import config

TABLES_DIR = config.RESULTS_DIR / "tables"


def load_results(path=config.RESULTS_CSV, allow_dirty: bool = False) -> pd.DataFrame:
    """Read results.csv. Rows from a '-dirty' commit are dropped unless allow_dirty (CLAUDE.md §12)."""
    df = pd.read_csv(path)
    if not allow_dirty and "git_commit" in df:
        df = df[~df["git_commit"].astype(str).str.endswith("-dirty")]
    for c in ("aggregation", "class_weight", "ablation", "imbalance", "overlap"):
        if c in df:
            df[c] = df[c].fillna("")
    if "per_class_recall" in df:
        df["per_class_recall"] = df["per_class_recall"].apply(
            lambda s: json.loads(s) if isinstance(s, str) and s else None)
    return df


def model_label(row) -> str:
    """e.g. 'lr/ovo/coupling', 'rbf_svm/ovo'."""
    parts = [row["learner"], row["strategy"]]
    if row.get("aggregation"):
        parts.append(row["aggregation"])
    return "/".join(parts)


def summary_table(df, rows, cols, metric, fmt="{:.3f}", seed_mean_first=True):
    """Pivot of 'mean ± std'. If seed_mean_first, folds are averaged within each seed first so the
    std is across seeds (5 runs), matching 'mean and standard deviation over 5 runs' (§4.4)."""
    d = df.copy()
    if seed_mean_first and "fold" in d:
        d = d.groupby(list(rows) + list(cols) + ["seed"], dropna=False)[metric].mean().reset_index()
    g = d.groupby(list(rows) + list(cols), dropna=False)[metric].agg(["mean", "std"]).reset_index()
    g["cell"] = [fmt.format(m) + " ± " + fmt.format(0.0 if pd.isna(s) else s)
                 for m, s in zip(g["mean"], g["std"])]
    return g.pivot_table(index=list(rows), columns=list(cols), values="cell", aggfunc="first")


def write_table(table: pd.DataFrame, name: str, caption: str = ""):
    """Write markdown, LaTeX and CSV versions to results/tables/."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / f"{name}.csv")
    (TABLES_DIR / f"{name}.md").write_text(
        (f"**{caption}**\n\n" if caption else "") + table.to_markdown() + "\n", encoding="utf-8")
    (TABLES_DIR / f"{name}.tex").write_text(
        table.to_latex(caption=caption or None, label=f"tab:{name}"), encoding="utf-8")
    return TABLES_DIR / f"{name}.md"