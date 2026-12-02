"""One consistent, quiet chart style for every notebook.

Thin marks, hairline grids, a single accent color per series, and text in
neutral ink. Colors are a colorblind-validated categorical palette.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRAY = "#b9b8b3"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"
SEQUENTIAL = "Blues"


def use_style() -> None:
    """Apply the project chart style to matplotlib."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "text.color": INK,
            "legend.frameon": False,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, AQUA]),
        }
    )


def bar_probs(
    probs: pd.Series,
    title: str = "",
    top: int = 12,
    ax: plt.Axes | None = None,
    color: str = BLUE,
    highlight: str | None = None,
    xlabel: str = "probability",
) -> plt.Axes:
    """Horizontal bars for a next-word distribution, most likely word on top."""
    data = probs.head(top)[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 0.32 * len(data) + 0.9))
    colors = [ORANGE if w == highlight else color for w in data.index]
    ax.barh([repr(w) if w.strip() in {".", ",", ";", ":", "!", "?"} else w for w in data.index],
            data.values, color=colors, height=0.62)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    is_prob = xlabel == "probability"
    for y, v in enumerate(data.values):
        label = f"{v:.1%}" if is_prob else (f"{v:,.0f}" if abs(v) >= 10 else f"{v:.2f}")
        ax.text(max(v, 0), y, " " + label, va="center", fontsize=9, color=INK_2)
    ax.set_xlim(min(0, data.min() * 1.1), data.max() * 1.18)
    if is_prob:
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    if title:
        ax.set_title(title)
    return ax


def heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str = "",
    ax: plt.Axes | None = None,
    fmt: str = "{:.2f}",
    cmap: str = SEQUENTIAL,
    annotate: bool = True,
) -> plt.Axes:
    """A labelled single-hue heatmap (used for attention weights and bigram tables)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(0.6 * len(col_labels) + 2, 0.5 * len(row_labels) + 1.2))
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(matrix.max(), 1e-9), aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    hi = matrix.max()
    for i in range(matrix.shape[0] if annotate else 0):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if v > 0:
                label = fmt.format(v)
                if fmt in ("{:.0f}", "{:.1f}", "{:.2f}") and float(label) == 0:
                    # tiny but not zero: show "<1", "<0.1" or "<0.01"
                    decimals = len(label.split(".")[1]) if "." in label else 0
                    label = "<" + fmt.format(10.0**-decimals)
                ax.text(j, i, label, ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 * hi else INK_2)
    if title:
        ax.set_title(title)
    return ax
