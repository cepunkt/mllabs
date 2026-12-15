# SPDX-License-Identifier: CC0-1.0
"""Reusable single-axis matplotlib panel primitives driven strictly by `PlotSeries` data."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from mllabs.contracts import PlotSeries


def _plot_series_list(ax: Any, series_list: Sequence[PlotSeries]) -> None:
    for s in series_list:
        ax.plot(s.xs, s.ys, marker=s.marker, color=s.color, linewidth=1.9, label=s.label)
        if s.vline is not None:
            ax.axvline(s.vline, color=s.color, linestyle=":", alpha=0.65)
        if s.point_labels is not None:
            for x_v, y_v, txt in zip(s.xs, s.ys, s.point_labels, strict=True):
                if txt:
                    ax.annotate(
                        txt,
                        (x_v, y_v),
                        textcoords="offset points",
                        xytext=s.label_offset,
                        fontsize=7.5,
                        color=s.color,
                    )


def draw_rank_saturation_ax(
    ax: Any,
    series_list: Sequence[PlotSeries],
    *,
    title: str = "Active Rank d_eff vs. Width d",
    xlabel: str = "Configured Width d (d_model)",
    ylabel: str = "Post-Carve SVD Effective Rank d_eff",
    show_legend: bool = True,
) -> None:
    """Plot `d_eff` curves against `y = x` zero-slack ceiling."""
    _plot_series_list(ax, series_list)
    max_x = max((max(s.xs) for s in series_list if s.xs), default=32.0)
    diag = np.linspace(0.0, max_x, 50)
    ax.plot(diag, diag, linestyle="--", color="#888888", linewidth=1.1, label="y = d (zero slack)")
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(fontsize=7.8, loc="upper left")


def draw_metric_curve_ax(
    ax: Any,
    series_list: Sequence[PlotSeries],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    zero_floor: bool = True,
    show_legend: bool = False,
) -> None:
    """Plot 1D scaling or trajectory curves across any axis."""
    _plot_series_list(ax, series_list)
    if zero_floor:
        ax.axhline(0.0, linestyle="--", color="#555555", linewidth=1.0)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(fontsize=7.8)


def draw_f5_closure_ax(
    ax: Any,
    series_list: Sequence[PlotSeries],
    *,
    title: str = "Joint Closure Plane (Elim_live, InvalidMass)",
    show_legend: bool = False,
) -> None:
    """Plot joint `(Elim_live, InvalidMass)` state-plane trajectories around `(0, 0)` crosshairs."""
    _plot_series_list(ax, series_list)
    ax.axvline(0.0, linestyle="--", color="#555555", linewidth=1.0)
    ax.axhline(0.0, linestyle="--", color="#555555", linewidth=1.0)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Mean Elim_live (nats; 0.0 = carved-to-rule)")
    ax.set_ylabel("Mean InvalidMass")
    ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(fontsize=7.8)
