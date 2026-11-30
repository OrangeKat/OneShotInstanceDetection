#!/usr/bin/env python3
"""Generate the Week 4 cost card for the LinkedIn post."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ACCENT = "#E4572E"
ACCENT_WASH = "#FBE9E3"
BASE = "#C9D6DF"
BASE_EDGE = "#8FA3B0"
INK = "#1F2933"
MUTED = "#66727D"
GRID = "#E4E9ED"

# name, parameters (M), p50 latency (ms), peak GPU (MiB)
# Latency-sorted; all values from the chosen-reference FlickrLogos-32 run.
MODELS = [
    ("SuperPoint+LG", 13.152466, 84.7, 2857.5),
    ("ALIKED+LG", 12.561981, 96.2, 1743.1),
    ("LoFTR", 11.561456, 122.0, 1380.6),
    ("OSID", 86.942081, 151.5, 953.4),
    ("FlexGlue", 142.436848, 287.2, 2267.3),
    ("RoMa", 111.288336, 1722.7, 4467.2),
]
OSID_INDEX = 3


def main() -> int:
    """Render the cost card.

    Returns:
        Process exit code.
    """
    output = Path("docs/devnotes/images/week4/week4_cost.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "text.color": INK,
        }
    )
    fig = plt.figure(figsize=(10, 6.6), facecolor="white")
    grid = fig.add_gridspec(
        1,
        3,
        left=0.19,
        right=0.95,
        top=0.70,
        bottom=0.30,
        wspace=0.48,
    )
    fig.text(
        0.06,
        0.93,
        "The cost side: smaller, faster, lighter",
        fontsize=20,
        fontweight="bold",
        color=INK,
        ha="left",
    )
    fig.text(
        0.06,
        0.885,
        "OSID vs the learned baselines on the same 2,528 FlickrLogos-32 pairs  ·  "
        "lower is better in every panel",
        fontsize=10,
        color=MUTED,
        ha="left",
    )
    fig.add_artist(
        plt.Line2D(
            [0.06, 0.94],
            [0.855, 0.855],
            color=ACCENT,
            linewidth=2.0,
            transform=fig.transFigure,
        )
    )

    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1], sharey=None),
        fig.add_subplot(grid[0, 2], sharey=None),
    ]
    for axis in axes:
        axis.set_ylim(len(MODELS) - 0.5, -0.5)
        axis.axhspan(
            OSID_INDEX - 0.5,
            OSID_INDEX + 0.5,
            color=ACCENT_WASH,
            zorder=0,
        )
        for spine in ("top", "right", "bottom", "left"):
            axis.spines[spine].set_visible(False)
        axis.tick_params(axis="y", length=0, pad=6)
        axis.tick_params(axis="x", length=0, labelsize=7.5)
        axis.grid(axis="x", color=GRID, linewidth=0.9)
        axis.set_axisbelow(True)

    names = [model[0] for model in MODELS]
    positions = np.arange(len(MODELS))
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(names, fontsize=9)
    for axis in axes[1:]:
        axis.set_yticks(positions)
        axis.set_yticklabels([])
        axis.tick_params(axis="y", length=0)

    weights_mb = np.asarray([model[1] * 4 for model in MODELS])
    latency = np.asarray([model[2] for model in MODELS])
    memory = np.asarray([model[3] for model in MODELS])

    _bars(
        axes[0],
        positions,
        weights_mb,
        [f"{model[1]:.1f} M · {mb:.0f} MB" for model, mb in zip(MODELS, weights_mb)],
        "Weights",
        "parameters · approx. fp32 size",
        x_max=820,
        ticks=[0, 200, 400, 600, 800],
    )
    _bars(
        axes[1],
        positions,
        latency,
        [f"{value:.0f} ms" for value in latency],
        "Latency p50",
        "milliseconds per pair",
        x_max=2050,
        ticks=[0, 500, 1000, 1500, 2000],
    )
    _bars(
        axes[2],
        positions,
        memory,
        [f"{value:.0f} MiB" for value in memory],
        "Peak GPU memory",
        "MiB during the run",
        x_max=5200,
        ticks=[0, 1000, 2000, 3000, 4000, 5000],
    )
    for axis in axes:
        axis.set_xlim(0, axis.get_xlim()[1])

    fig.text(
        0.06,
        0.205,
        "OSID: 348 MB  ·  152 ms p50  ·  953 MiB",
        fontsize=13,
        fontweight="bold",
        color=INK,
        ha="left",
    )
    fig.text(
        0.06,
        0.165,
        "39% smaller and 1.9x faster than FlexGlue  ·  11x faster than RoMa "
        "at 68% of its AP",
        fontsize=12,
        fontweight="bold",
        color=ACCENT,
        ha="left",
    )
    fig.text(
        0.06,
        0.118,
        "Lowest peak GPU memory of the six learned matchers. The lightweight "
        "sparse models remain smaller and faster;",
        fontsize=8.5,
        color=MUTED,
        ha="left",
    )
    fig.text(
        0.06,
        0.093,
        "OSID trades that for accuracy and no training.",
        fontsize=8.5,
        color=MUTED,
        ha="left",
    )
    fig.text(
        0.06,
        0.048,
        "FlickrLogos-32, 2,528 pairs. p50 and peak memory from each model's "
        "benchmark run. Classical matchers excluded (no learned weights).",
        fontsize=7.8,
        color=MUTED,
        ha="left",
    )
    fig.text(
        0.94,
        0.048,
        "Week 4  ·  OSID",
        fontsize=8.5,
        color=ACCENT,
        fontweight="bold",
        ha="right",
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"wrote {output}")
    return 0


def _bars(
    ax: plt.Axes,
    positions: np.ndarray,
    values: np.ndarray,
    labels: list[str],
    title: str,
    subtitle: str,
    *,
    x_max: float,
    ticks: list[int],
) -> None:
    """Draw one horizontal bar panel.

    Args:
        ax: Target axes.
        positions: Row positions.
        values: Bar values.
        labels: Value labels.
        title: Panel title.
        subtitle: Panel subtitle.
        x_max: X-axis upper limit.
        ticks: X-axis tick positions.
    """
    colors = [ACCENT if index == OSID_INDEX else BASE for index in positions]
    edges = [ACCENT if index == OSID_INDEX else BASE_EDGE for index in positions]
    ax.barh(
        positions,
        values,
        height=0.62,
        color=colors,
        edgecolor=edges,
        linewidth=0.8,
        zorder=2,
    )
    for position, value, label in zip(positions, values, labels):
        ax.text(
            value + x_max * 0.018,
            position,
            label,
            va="center",
            ha="left",
            fontsize=8.0,
            color=INK,
            zorder=3,
        )
    ax.set_xlim(0, x_max)
    ax.set_xticks(ticks)
    ax.text(
        0.0,
        1.18,
        title,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )
    ax.text(
        0.0,
        1.07,
        subtitle,
        transform=ax.transAxes,
        fontsize=7.8,
        color=MUTED,
        ha="left",
        va="bottom",
    )


if __name__ == "__main__":
    raise SystemExit(main())
