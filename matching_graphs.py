"""
Plot storage cost (bytes/card) against the other match statistics,
one colour per classifier family, points connected in order of size.

Usage
-----
    import mtg_plots as mp
    df = mp.load_data("Mtg_Match_Data_-_real.csv")

    mp.plot_bytes_vs(df, "top1")                       # single metric
    mp.plot_all_metrics(df, save="bytes_vs_all.png")   # 2x2 grid
    mp.plot_pareto(df, "top1")                         # best accuracy per byte budget
    mp.plot_bytes_vs(df, "ms/q", annotate_k=True)      # label each point with its k
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

BYTES_COL = "B/card"

# Display label + "higher is better?" for each metric column
METRICS = {
    "top1":   ("Top-1 accuracy (%)",  True),
    "top3":   ("Top-3 accuracy (%)",  True),
    "name@1": ("Name@1 accuracy (%)", True),
    "ms/q":   ("Latency (ms / query)", False),
}

# One fixed colour per family so every figure agrees
FAMILY_COLORS = {
    "gaussian": "#1f77b4",
    "sparse":   "#ff7f0e",
    "signbits": "#2ca02c",
    "pca":      "#d62728",
    "pcabits":  "#9467bd",
    "legacy":     "#7f7f7f",
    "uncompressed": "#000000",
}
FAMILY_MARKERS = {
    "gaussian": "o", "sparse": "s", "signbits": "^", "pca": "D",
    "pcabits": "v", "legacy": "X", "uncompressed": "*",
}

# Families whose rows are *different methods*, not a sweep over k.
# Connecting them with a line would imply an ordering that doesn't exist,
# so they are drawn as markers only.
UNCONNECTED_FAMILIES = {"legacy", "uncompressed"}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_data(path):
    """Read the CSV and add a `family` column (the part of `method` before '/')."""
    df = pd.read_csv(path)
    df["family"] = df["method"].str.split("/").str[0]
    return df


def _family_order(df):
    """Families in a stable order: known ones first, then anything new."""
    known = [f for f in FAMILY_COLORS if f in set(df["family"])]
    extra = sorted(set(df["family"]) - set(FAMILY_COLORS))
    return known + extra


def _style(family):
    return (
        FAMILY_COLORS.get(family, "#333333"),
        FAMILY_MARKERS.get(family, "o"),
    )


# --------------------------------------------------------------------------- #
# Core plot
# --------------------------------------------------------------------------- #

def plot_bytes_vs(df, metric, ax=None, logx=True, annotate_k=False,
                  legend=True, title=None, save=None):
    """
    Scatter + line plot of bytes/card (x) against `metric` (y).

    Each family gets one colour and its points are joined in order of
    increasing bytes. Families listed in UNCONNECTED_FAMILIES get markers only.

    Parameters
    ----------
    df          : DataFrame from load_data()
    metric      : one of "top1", "top3", "name@1", "ms/q"
    ax          : existing Axes to draw on (creates a new figure if None)
    logx        : log-scale x axis (recommended: bytes span 2 to 9216)
    annotate_k  : write the k value next to each swept point
    legend      : draw the family legend on this axes
    save        : optional path to save the figure (only when ax is None)
    """
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 5.5))

    ylabel = METRICS[metric][0]

    for fam in _family_order(df):
        sub = df[df["family"] == fam].sort_values(BYTES_COL)
        color, marker = _style(fam)
        connect = fam not in UNCONNECTED_FAMILIES and len(sub) > 1

        ax.plot(
            sub[BYTES_COL], sub[metric],
            color=color, marker=marker,
            linestyle="-" if connect else "none",
            linewidth=1.8, markersize=11 if marker == "*" else 7,
            markeredgecolor="white", markeredgewidth=0.6,
            label=fam, zorder=3,
        )

        if annotate_k and "k" in sub and sub["k"].notna().any():
            for _, r in sub.dropna(subset=["k"]).iterrows():
                ax.annotate(
                    f"{int(r['k'])}", (r[BYTES_COL], r[metric]),
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=7, color=color,
                )

    if logx:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_xlabel("Bytes per card" + (" (log scale)" if logx else ""))
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"{ylabel} vs storage per card")
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.1)

    if legend:
        ax.legend(title="Family", frameon=True, fontsize=9)

    if own_fig:
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=200, bbox_inches="tight")
        return fig, ax
    return ax


# --------------------------------------------------------------------------- #
# Grid of every metric
# --------------------------------------------------------------------------- #

def plot_all_metrics(df, metrics=("top1", "top3", "name@1", "ms/q"),
                     logx=True, annotate_k=False, save=None):
    """2x2 (or n-panel) grid of bytes vs each metric with one shared legend."""
    n = len(metrics)
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.6 * nrows),
                             sharex=True, squeeze=False)
    flat = axes.ravel()

    for ax, m in zip(flat, metrics):
        plot_bytes_vs(df, m, ax=ax, logx=logx, annotate_k=annotate_k,
                      legend=False)
    for ax in flat[n:]:
        ax.set_visible(False)

    # one legend for the whole figure
    handles = []
    for fam in _family_order(df):
        color, marker = _style(fam)
        connect = (fam not in UNCONNECTED_FAMILIES
                   and (df["family"] == fam).sum() > 1)
        handles.append(Line2D([], [], color=color, marker=marker,
                              linestyle="-" if connect else "none",
                              markersize=8, label=fam))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               title="Family", frameon=False, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Storage per card vs match statistics", fontsize=14)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig, axes


# --------------------------------------------------------------------------- #
# Pareto view: what's the best you can do for a given byte budget?
# --------------------------------------------------------------------------- #

def pareto_frontier(df, metric):
    """Rows not beaten by any row that uses fewer-or-equal bytes."""
    higher_better = METRICS[metric][1]
    d = df.sort_values([BYTES_COL, metric], ascending=[True, not higher_better])
    best, keep = None, []
    for idx, row in d.iterrows():
        v = row[metric]
        if best is None or (v > best if higher_better else v < best):
            keep.append(idx)
            best = v
    return df.loc[keep]


def plot_pareto(df, metric="top1", logx=True, annotate=True, save=None):
    """
    Same coloured, connected family lines as plot_bytes_vs, with the overall
    Pareto frontier (best value achievable at each byte budget) overlaid
    as a black step line.
    """
    fig, ax = plot_bytes_vs(df, metric, logx=logx, legend=False)
    front = pareto_frontier(df, metric).sort_values(BYTES_COL)

    ax.step(front[BYTES_COL], front[metric], where="post",
            color="black", linestyle="--", linewidth=1.2, alpha=0.7,
            zorder=2, label="frontier")
    ax.scatter(front[BYTES_COL], front[metric], s=170, facecolors="none",
               edgecolors="black", linewidths=1.3, zorder=4)

    if annotate:
        for _, r in front.iterrows():
            k = "" if pd.isna(r["k"]) else f" k={int(r['k'])}"
            ax.annotate(f"{r['method']}{k}", (r[BYTES_COL], r[metric]),
                        textcoords="offset points", xytext=(6, -12),
                        fontsize=7, rotation=0)

    ax.legend(title="Family", fontsize=9, frameon=True)
    ax.set_title(f"{METRICS[metric][0]} vs storage per card")
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig, ax


# --------------------------------------------------------------------------- #
# Run as a script
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    real_path = sys.argv[1] if len(sys.argv) > 1 else "./data/matches_results_real.csv"
    real_data = load_data(real_path)

    # plot_all_metrics(data, save="./writing/bytes_vs_all.png")
    plot_pareto(real_data, "top1", save="./writing/bytes_vs_top1_real.png")
    plot_pareto(real_data, "name@1", save="./writing/bytes_vs_name1_real.png")

    synthetic_path = sys.argv[2] if len(sys.argv) > 2 else "./data/matches_results_synthetic.csv"
    synthetic_data = load_data(synthetic_path)
    plot_pareto(synthetic_data, "top1", save="./writing/bytes_vs_top1_synthetic.png")
    plot_pareto(synthetic_data, "name@1", save="./writing/bytes_vs_name1_synthetic.png")
    plt.show()

