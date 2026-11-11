"""Query-scaling, gate-scaling and oracle cost-breakdown plots."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .style import SERIES, TEXT, TEXT_2, figure, finish


def plot_query_scaling(df: pd.DataFrame, path=None, view: str = "first_hit"):
    """Classical vs quantum queries against N (log2 x-axis). One line per method, averaged over fraud densities.

    ``df`` is the sweep table produced by :func:`qfraudscan.pipeline.run_sweep`.
    """
    if view == "first_hit":
        cols = [("classical_first_expected", "classical (expected)", SERIES[1]),
                ("quantum_first_total_mean", "quantum BBHT (oracle + verify)", SERIES[0])]
        title, ref = "Queries to the first suspicious transaction", "sqrt_N_over_M"
    else:
        cols = [("classical_all", "classical (full scan)", SERIES[1]),
                ("quantum_all_total", "quantum find-all (oracle + verify)", SERIES[0])]
        title, ref = "Queries to enumerate every suspicious transaction", "sqrt_NM"
    g = df[df["M"] > 0].groupby("N").mean(numeric_only=True).reset_index()
    fig, ax = figure(6.5, 4.0)
    for col, label, color in cols:
        ax.plot(g["N"], g[col], "-o", color=color, linewidth=2, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.plot(g["N"], g[ref], "--", color=TEXT_2, linewidth=1,
            label="√(N/M) ideal" if view == "first_hit" else "√(NM) ideal")
    ax.set_xscale("log", base=2)
    ax.set_xticks(g["N"], [str(int(n)) for n in g["N"]])
    return finish(fig, ax, title, "search-space size N", "queries (mean over densities)", path)


def plot_gate_scaling(df: pd.DataFrame, path=None):
    """Two-qubit gate cost per Grover iteration and the QROM share, against N."""
    g = df.groupby("N").mean(numeric_only=True).reset_index()
    fig, ax = figure(6.5, 4.0)
    ax.plot(g["N"], g["cx_per_iteration"], "-o", color=SERIES[0], linewidth=2, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label="CX per Grover iteration")
    ax.plot(g["N"], g["qrom_cx"], "-o", color=SERIES[1], linewidth=2, markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label="of which QROM data loading")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(g["N"], [str(int(n)) for n in g["N"]])
    return finish(fig, ax, "Circuit cost per Grover iteration", "search-space size N", "CX gates (log)", path)


def plot_cost_breakdown(cost: dict, path=None):
    """Horizontal bars: CX gates per oracle call by component, plus the diffuser."""
    parts = {k: v["cx"] for k, v in cost["components"].items()}
    parts["diffuser"] = cost["diffuser"]["cx"]
    names = list(parts)
    vals = np.array([parts[n] for n in names], dtype=float)
    total = vals.sum() or 1.0
    fig, ax = figure(6.5, 0.6 * len(names) + 1.4)
    ax.xaxis.grid(True, color="#e4e3df", linewidth=0.6)
    ax.yaxis.grid(False)
    ax.barh(names, vals, color=SERIES[0], height=0.55, edgecolor="none")
    for y, v in enumerate(vals):
        ax.text(v, y, f"  {int(v)}  ({v / total:.0%})", va="center", fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, vals.max() * 1.3 if vals.max() else 1)
    return finish(fig, ax, "CX gates per Grover iteration, by component", "CX gates", "", path, legend=False)
