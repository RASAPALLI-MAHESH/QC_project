"""Measurement histograms and success-probability-versus-iterations curves."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .style import NEUTRAL, SERIES, TEXT_2, figure, finish


def plot_measurement_histogram(counts: dict[int, int], N: int, marked, path=None,
                               title: str = "Measured index distribution", k: int | None = None):
    """Bar per transaction index. Marked (predicate-true) indices use series colour, others neutral."""
    marked = set(int(m) for m in marked)
    shots = max(sum(counts.values()), 1)
    xs = np.arange(N)
    freq = np.array([counts.get(int(x), 0) / shots for x in xs])
    fig, ax = figure(max(6.0, min(14.0, N * 0.18)), 3.8)
    colors = [SERIES[0] if x in marked else NEUTRAL for x in xs]
    ax.bar(xs, freq, color=colors, width=0.8, edgecolor="none")
    ax.legend(handles=[Patch(color=SERIES[0], label="satisfies fraud predicate"),
                       Patch(color=NEUTRAL, label="normal")], frameon=False, fontsize=8)
    if N <= 32:
        width = max(1, int(np.ceil(np.log2(N))))
        ax.set_xticks(xs, [format(int(x), f"0{width}b") for x in xs], rotation=90, fontsize=7)
    ax.axhline(1 / N, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.text(N - 0.5, 1 / N, " uniform 1/N", color=TEXT_2, fontsize=7, va="bottom", ha="right")
    sub = f" after k={k} iterations" if k is not None else ""
    return finish(fig, ax, title + sub, "transaction index", "measurement frequency", path, legend=False)


def plot_success_vs_iterations(P: np.ndarray, marked, N: int, path=None,
                               title: str = "Success probability vs Grover iterations"):
    """Simulated P(marked) for each iteration count, with the sin²((2k+1)θ) theory curve."""
    marked = list(int(m) for m in marked)
    M = len(marked)
    ks = np.arange(P.shape[0])
    sim = P[:, marked].sum(axis=1) if M else np.zeros(len(ks))
    fine = np.linspace(0, ks[-1], 200)
    theta = np.arcsin(np.sqrt(M / N)) if M else 0.0
    fig, ax = figure(6.5, 3.8)
    ax.plot(fine, np.sin((2 * fine + 1) * theta) ** 2, color=SERIES[1], linewidth=2,
            label="theory sin²((2k+1)θ)")
    ax.plot(ks, sim, "o", color=SERIES[0], markersize=7, markeredgecolor="white", markeredgewidth=1.5,
            label="Aer simulation")
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return finish(fig, ax, f"{title} (N={N}, M={M})", "Grover iterations k", "P(measure marked index)", path)
