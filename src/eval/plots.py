"""Figures for the report (registry in docs/report_outline.md).

F2  decision_boundaries()   2D K=3 decision regions, one panel per model
F3  reliability_diagram()   accuracy vs confidence per bin (LR only), with ECE in the title
F4  recall_vs_rho()         minority-class recall vs OvA imbalance ratio rho_k
F5  time_vs_k()             train / inference time vs K on log-log axes with slope guides

Colors follow the entity, never its rank: each strategy has a fixed color AND a fixed marker
(secondary encoding, so color is never the only cue). Every figure is saved as PNG + PDF
under figures/.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.eval.metrics import ece, reliability_curve  # noqa: E402

# Fixed categorical order (validated reference palette, slots 1-6).
STRATEGY_STYLE = {
    "ova": {"color": "#257de0", "marker": "o", "label": "OvA"},
    "ovo": {"color": "#f47230", "marker": "s", "label": "OvO"},
    "softmax": {"color": "#00b894", "marker": "^", "label": "Softmax"},
}
LEARNER_LINESTYLE = {"lr": "-", "linear_svm": "--", "rbf_svm": ":"}
REGION_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def savefig(fig, name: str):
    """Save to figures/<name>.png and .pdf; returns the PNG path."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    png = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(config.FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return png


# --------------------------------------------------------------------------- F3 reliability

def reliability_diagram(ax, y_true, proba, title="", n_bins=config.ECE_BINS, color="#257de0"):
    """Bars = per-bin accuracy, diagonal = perfect calibration, thin gap bars = |acc - conf|.
    Empty bins are left blank. Bin counts shown as a small histogram strip at the bottom."""
    c = reliability_curve(y_true, proba, n_bins)
    centers = (c["edges"][:-1] + c["edges"][1:]) / 2
    width = 1.0 / n_bins
    nz = c["count"] > 0
    ax.bar(centers[nz], c["acc"][nz], width=width * 0.9, color=color, alpha=0.85,
           label="accuracy", zorder=2)
    ax.bar(centers[nz], (c["conf"] - c["acc"])[nz], bottom=c["acc"][nz], width=width * 0.9,
           color="none", edgecolor="#d1452c", hatch="///", linewidth=0.6, label="gap", zorder=3)
    ax.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1, label="perfect", zorder=4)
    frac = c["count"] / max(c["count"].sum(), 1)
    ax.bar(centers, frac * 0.15, width=width * 0.9, color=INK2, alpha=0.35, zorder=1)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("confidence", fontsize=8, color=INK)
    ax.set_ylabel("accuracy", fontsize=8, color=INK)
    ax.set_title(f"{title}\nECE = {ece(y_true, proba, n_bins):.3f}", fontsize=9, color=INK)
    _style(ax)
    return ax


def reliability_grid(entries, name, ncols=3):
    """entries: list of (title, y_true, proba, strategy). One panel each; saves the figure."""
    n = len(entries)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax, (title, yt, p, strat) in zip(axes.flat, entries):
        reliability_diagram(ax, yt, p, title, color=STRATEGY_STYLE.get(strat, {}).get("color", "#257de0"))
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    return savefig(fig, name)


# --------------------------------------------------------------------------- F2 boundaries

def decision_boundary(ax, model, X, y, K, title="", h=300, pad=0.5, max_points=600, seed=0):
    """Filled predicted regions over a grid on the (already standardized) 2D X, plus a
    subsample of points. Models must already be fitted on 2D features."""
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    gx, gy = np.meshgrid(np.linspace(x0, x1, h), np.linspace(y0, y1, h))
    Z = model.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    cmap = matplotlib.colors.ListedColormap(REGION_COLORS[:K])
    ax.contourf(gx, gy, Z, levels=np.arange(K + 1) - 0.5, cmap=cmap, alpha=0.22)
    ax.contour(gx, gy, Z, levels=np.arange(K) + 0.5, colors=INK, linewidths=0.7)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(max_points, len(y)), replace=False)
    markers = ["o", "s", "^", "D", "v", "P"]
    for k in range(K):
        m = idx[y[idx] == k]
        ax.scatter(X[m, 0], X[m, 1], s=9, marker=markers[k % 6], color=REGION_COLORS[k],
                   edgecolor="white", linewidth=0.3, label=f"class {k}")
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)
    return ax


def decision_boundaries(models, X, y, K, name, ncols=3):
    """models: list of (title, fitted_model). Saves one figure with a panel per model."""
    n = len(models)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.3 * nrows), squeeze=False)
    for ax, (title, m) in zip(axes.flat, models):
        decision_boundary(ax, m, X, y, K, title)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=K, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return savefig(fig, name)


# --------------------------------------------------------------------------- F5 time vs K

def time_vs_k(df, name, time_col="train_time_s", title=None):
    """df columns: K, learner, strategy, <time_col> (one row per seed/repeat). Plots median with
    min-max band per (learner, strategy) on log-log axes, plus dotted slope-1 and slope-2 guides
    anchored at the smallest K."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    g = df.groupby(["learner", "strategy", "K"])[time_col].agg(["median", "min", "max"]).reset_index()
    for (learner, strat), d in g.groupby(["learner", "strategy"]):
        st = STRATEGY_STYLE[strat]
        ax.plot(d["K"], d["median"], linestyle=LEARNER_LINESTYLE.get(learner, "-"),
                marker=st["marker"], markersize=6, color=st["color"], linewidth=2,
                label=f"{learner} {st['label']}")
        ax.fill_between(d["K"], d["min"], d["max"], color=st["color"], alpha=0.12, linewidth=0)
    Ks = np.array(sorted(df["K"].unique()), dtype=float)
    if len(Ks) > 1:
        y0 = g[g["K"] == Ks[0]]["median"].median()
        for p, lab in ((1, "∝ K"), (2, "∝ K²")):
            ax.plot(Ks, y0 * (Ks / Ks[0]) ** p, color=INK2, linestyle=(0, (1, 2)), linewidth=1)
            ax.annotate(lab, (Ks[-1], y0 * (Ks[-1] / Ks[0]) ** p), fontsize=7, color=INK2,
                        xytext=(3, 0), textcoords="offset points", va="center")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xticks(Ks), ax.set_xticklabels([str(int(k)) for k in Ks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("number of classes K", fontsize=9, color=INK)
    ax.set_ylabel(time_col.replace("_s", " (s)").replace("_", " "), fontsize=9, color=INK)
    if title:
        ax.set_title(title, fontsize=10, color=INK)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    return savefig(fig, name)


# --------------------------------------------------------------------------- F4 recall vs rho

def recall_vs_rho(points, name, title="Per-class recall vs OvA imbalance ratio"):
    """points: DataFrame with columns rho, recall, strategy (and optional class_weight).
    One marker per (cell, seed, class); filled = class_weight none, hollow = balanced."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    points = points.copy()
    if "class_weight" not in points:
        points["class_weight"] = "none"
    for (strat, cw), d in points.groupby(["strategy", "class_weight"]):
        st = STRATEGY_STYLE[strat]
        hollow = cw == "balanced"
        ax.scatter(d["rho"], d["recall"], s=22, marker=st["marker"],
                   facecolor="none" if hollow else st["color"], edgecolor=st["color"],
                   linewidth=1, alpha=0.75,
                   label=f"{st['label']}" + (" (balanced)" if hollow else ""))
    ax.set_xscale("log")
    ax.set_xlabel("ρ_k = (N − N_k) / N_k", fontsize=9, color=INK)
    ax.set_ylabel("recall of class k", fontsize=9, color=INK)
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=10, color=INK)
    _style(ax)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return savefig(fig, name)


# --------------------------------------------------------------------------- ablation bars

def ablation_bars(df, metric, variant_col, group_col, name, title=None):
    """Grouped bars: x = group (e.g. dataset), one bar per variant, mean ± std error bars.
    Variant colors follow REGION_COLORS in the order the variants first appear (fixed per call)."""
    variants = list(dict.fromkeys(df[variant_col]))
    groups = list(dict.fromkeys(df[group_col]))
    g = df.groupby([group_col, variant_col])[metric].agg(["mean", "std"])
    w = 0.8 / len(variants)
    fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(groups) + 2), 3.6))
    x = np.arange(len(groups))
    for i, v in enumerate(variants):
        m = [g.loc[(gr, v), "mean"] if (gr, v) in g.index else np.nan for gr in groups]
        s = [g.loc[(gr, v), "std"] if (gr, v) in g.index else 0 for gr in groups]
        ax.bar(x + (i - (len(variants) - 1) / 2) * w, m, w * 0.92, yerr=s, capsize=2,
               color=REGION_COLORS[i % len(REGION_COLORS)], label=str(v),
               error_kw={"elinewidth": 0.8, "ecolor": INK2})
    ax.set_xticks(x), ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(metric, fontsize=9, color=INK)
    if title:
        ax.set_title(title, fontsize=10, color=INK)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=len(variants))
    fig.tight_layout()
    return savefig(fig, name)