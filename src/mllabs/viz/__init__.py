# SPDX-License-Identifier: CC0-1.0
"""Data-driven visualization primitives for `mllabs` (zero experiment-specific `if/elif` branches)."""

from mllabs.viz.color_strips import StripColumn, render_color_strip_columns
from mllabs.viz.io import save_deterministic_svg
from mllabs.viz.panels import draw_f5_closure_ax, draw_metric_curve_ax, draw_rank_saturation_ax
from mllabs.viz.simplex_strip import SimplexTimeLapsePanel, render_simplex_time_lapse

__all__ = [
    "SimplexTimeLapsePanel",
    "StripColumn",
    "draw_f5_closure_ax",
    "draw_metric_curve_ax",
    "draw_rank_saturation_ax",
    "render_color_strip_columns",
    "render_simplex_time_lapse",
    "save_deterministic_svg",
]
