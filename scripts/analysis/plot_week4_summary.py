#!/usr/bin/env python3
"""Generate the Week 4 LinkedIn scorecard."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ACCENT = "#E4572E"
BASE = "#C9D6DF"
BASE_EDGE = "#8FA3B0"
INK = "#1F2933"
MUTED = "#66727D"
GRID = "#E4E9ED"

FLICKR_AP = {
    "RoMa": 0.770,
    "FlexGlue": 0.585,
    "OSID": 0.521,
    "SuperPoint+LG": 0.509,
    "LoFTR": 0.508,
    "SIFT": 0.482,
    "ALIKED+LG": 0.424,
    "AKAZE": 0.315,
    "ORB": 0.245,
}
HPATCHES = {
    "RoMa": (0.915, 0.841),
    "OSID": (0.909, 0.855),
    "FlexGlue": (0.881, 0.791),
    "ALIKED+LG": (0.864, 0.778),
    "LoFTR": (0.847, 0.762),
    "SuperPoint+LG": (0.807, 0.748),
    "AKAZE": (0.752, 0.586),
    "SIFT": (0.734, 0.705),
    "ORB": (0.720, 0.529),
}
RPC_HIT = {
    "FlexGlue": 0.463,
    "SIFT": 0.451,
    "RoMa": 0.427,
    "AKAZE": 0.400,
    "ORB": 0.312,
    "ALIKED+LG": 0.208,
    "SuperPoint+LG": 0.199,
    "LoFTR": 0.086,
    "OSID": 0.068,
}
PRW_HIT = {
    "RoMa": 0.115,
    "LoFTR": 0.0115,
    "SuperPoint+LG": 0.0086,
    "OSID": 0.0039,
    "FlexGlue": 0.0033,
    "ALIKED+LG": 0.0025,
    "SIFT": 0.0008,
    "AKAZE": 0.0002,
    "ORB": 0.0,
}


def main() -> int:
    """Render the scorecard.

    Returns:
        Process exit code.
    """
    output = Path("docs/devnotes/images/week4/week4_scorecard.png")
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
    fig = plt.figure(figsize=(10, 10), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        left=0.20,
        right=0.94,
        top=0.80,
        bottom=0.13,
        hspace=0.60,
        wspace=0.72,
    )
    fig.text(
        0.06,
        0.955,
        "One-shot instance matching with a frozen backbone",
        fontsize=20,
        fontweight="bold",
        color=INK,
        ha="left",
    )
    fig.text(
        0.06,
        0.918,
        "Training-free  ·  SuperPoint + DINOv3 ViT-B/16  ·  86.9M params  ·  "
        "152 ms p50 on Flickr",
        fontsize=10.5,
        color=MUTED,
        ha="left",
    )
    fig.add_artist(
        Line2D(
            [0.06, 0.94],
            [0.895, 0.895],
            color=ACCENT,
            linewidth=2.0,
            transform=fig.transFigure,
        )
    )

    _bar_panel(
        fig.add_subplot(grid[0, 0]),
        FLICKR_AP,
        "FlickrLogos-32",
        "AP@0.5  ·  instance logos",
        "3rd / 9",
        max_value=0.92,
        value_format="{:.3f}",
    )
    _dumbbell_panel(
        fig.add_subplot(grid[0, 1]),
        HPATCHES,
        "HPatches",
        "MMA@3 filled  ·  HEA@3 hollow  ·  matcher validation",
        "2nd MMA / 1st HEA",
    )
    _bar_panel(
        fig.add_subplot(grid[1, 0]),
        RPC_HIT,
        "RPC",
        "hit rate  ·  category-level products",
        "9th / 9",
        max_value=0.55,
        value_format="{:.3f}",
    )
    _prw_panel(fig.add_subplot(grid[1, 1]))

    fig.text(
        0.06,
        0.072,
        "Same pairs and protocol for all nine models. OSID applies a "
        "training-free rejection policy; the baselines return a box on every pair.",
        fontsize=8.5,
        color=MUTED,
        ha="left",
    )
    fig.text(
        0.06,
        0.048,
        "HPatches is matcher validation, not detection AP. PRW is a 200-query "
        "subset, shown as hit rate because AP is saturated.",
        fontsize=8.5,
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


def _bar_panel(
    ax: plt.Axes,
    values: dict[str, float],
    title: str,
    subtitle: str,
    badge: str,
    *,
    max_value: float,
    value_format: str,
) -> None:
    """Draw a horizontal bar panel.

    Args:
        ax: Target axes.
        values: Model to metric.
        title: Panel title.
        subtitle: Panel subtitle.
        badge: Rank annotation.
        max_value: Upper x limit.
        value_format: Value label format.
    """
    models = list(values)
    numbers = np.asarray([values[model] for model in models])
    positions = np.arange(len(models))
    colors = [ACCENT if model == "OSID" else BASE for model in models]
    edges = [ACCENT if model == "OSID" else BASE_EDGE for model in models]
    ax.barh(
        positions,
        numbers,
        height=0.62,
        color=colors,
        edgecolor=edges,
        linewidth=0.8,
    )
    for position, value in zip(positions, numbers):
        ax.text(
            value + max_value * 0.018,
            position,
            value_format.format(value),
            va="center",
            ha="left",
            fontsize=8.2,
            color=INK,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(models, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max_value)
    ax.set_xticks([])
    ax.grid(axis="x", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    _panel_header(ax, title, subtitle, badge)


def _dumbbell_panel(
    ax: plt.Axes,
    values: dict[str, tuple[float, float]],
    title: str,
    subtitle: str,
    badge: str,
) -> None:
    """Draw a two-metric dumbbell panel.

    Args:
        ax: Target axes.
        values: Model to (MMA, HEA).
        title: Panel title.
        subtitle: Panel subtitle.
        badge: Rank annotation.
    """
    models = list(values)
    positions = np.arange(len(models))
    for position, model in zip(positions, models):
        mma, hea = values[model]
        color = ACCENT if model == "OSID" else BASE_EDGE
        ax.hlines(position, min(mma, hea), max(mma, hea), color=color, linewidth=1.6)
        ax.scatter(
            mma,
            position,
            s=42,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        ax.scatter(
            hea,
            position,
            s=38,
            facecolor="white",
            edgecolor=color,
            linewidth=1.4,
            zorder=3,
        )
        ax.text(
            max(mma, hea) + 0.012,
            position,
            f"{mma:.3f} / {hea:.3f}",
            va="center",
            ha="left",
            fontsize=7.4,
            color=INK,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(models, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.03)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.grid(axis="x", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    _panel_header(ax, title, subtitle, badge)


def _prw_panel(ax: plt.Axes) -> None:
    """Draw the PRW log-scale lollipop panel.

    Args:
        ax: Target axes.
    """
    models = list(PRW_HIT)
    positions = np.arange(len(models))
    floor = 5e-5
    for position, model in zip(positions, models):
        value = PRW_HIT[model]
        color = ACCENT if model == "OSID" else BASE_EDGE
        plotted = max(value, floor)
        ax.hlines(position, floor, plotted, color=color, linewidth=1.4)
        ax.scatter(
            plotted,
            position,
            s=34,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        label = "0" if value == 0 else f"{value:.4f}".rstrip("0").rstrip(".")
        ax.text(
            plotted * 1.35,
            position,
            label,
            va="center",
            ha="left",
            fontsize=7.4,
            color=INK,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(models, fontsize=9)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(floor, 0.25)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_xticklabels(["0.0001", "0.001", "0.01", "0.1"])
    ax.minorticks_off()
    ax.grid(axis="x", color=GRID, linewidth=0.9, which="major")
    ax.set_axisbelow(True)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    ax.text(
        0.0,
        -0.16,
        "log scale",
        transform=ax.transAxes,
        fontsize=7,
        color=MUTED,
        ha="left",
    )
    _panel_header(
        ax,
        "PRW",
        "hit rate  ·  full-frame people, 200 queries",
        "4th / 9",
    )


def _panel_header(ax: plt.Axes, title: str, subtitle: str, badge: str) -> None:
    """Draw a panel title, subtitle, and rank badge.

    Args:
        ax: Target axes.
        title: Panel title.
        subtitle: Panel subtitle.
        badge: Rank annotation.
    """
    ax.text(
        0.0,
        1.24,
        title,
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )
    ax.text(
        0.0,
        1.13,
        subtitle,
        transform=ax.transAxes,
        fontsize=8.2,
        color=MUTED,
        ha="left",
        va="bottom",
    )
    ax.text(
        1.0,
        1.22,
        badge,
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        color=INK,
        ha="right",
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#F2F4F6",
            "edgecolor": "none",
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())
