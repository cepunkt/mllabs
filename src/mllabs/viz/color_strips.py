# SPDX-License-Identifier: CC0-1.0
"""Data-driven color-swatch strip renderer (zero rig or tutorial `if/elif` dependencies)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from mllabs.viz.io import save_deterministic_svg


@dataclass(frozen=True)
class StripColumn:
    """One column of `[n_rows, seq_len]` RGBA tiles plus optional per-tile fault badges."""

    title: str
    rgba_rows: tuple[tuple[tuple[float, float, float, float], ...], ...]
    badges: tuple[tuple[str | None, ...], ...] | None = None


def render_color_strip_columns(
    columns: Sequence[StripColumn],
    *,
    suptitle: str,
    out_path: str | Path,
) -> Path:
    """Render side-by-side color-swatch grids from `StripColumn` records."""
    if not columns or not columns[0].rgba_rows:
        raise ValueError("columns must contain at least one non-empty StripColumn")

    n_cols = len(columns)
    n_rows = len(columns[0].rgba_rows)
    seq_t = len(columns[0].rgba_rows[0])
    fig, axes = plt.subplots(1, n_cols, figsize=(2.75 * n_cols, 0.58 * n_rows + 0.65), dpi=140)
    ax_list = [axes] if n_cols == 1 else list(axes)

    fig.suptitle(suptitle, fontsize=10.2, fontweight="bold", y=0.98)

    for col_i, col in enumerate(columns):
        ax = ax_list[col_i]
        ax.set_xlim(0, seq_t)
        ax.set_ylim(0, n_rows)
        ax.invert_yaxis()
        ax.set_xticks([t + 0.5 for t in range(seq_t)])
        ax.set_xticklabels([f"t={t}" for t in range(seq_t)], fontsize=8)
        ax.set_yticks([r_i + 0.5 for r_i in range(n_rows)])
        ax.set_yticklabels([f"#{r_i}" for r_i in range(n_rows)] if col_i == 0 else [], fontsize=8)
        ax.set_title(col.title, fontsize=9.5, fontweight="bold", pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

        for r_i, row_rgba in enumerate(col.rgba_rows):
            for t, rgba in enumerate(row_rgba):
                ax.add_patch(
                    patches.Rectangle(
                        (t + 0.06, r_i + 0.10),
                        0.88,
                        0.80,
                        linewidth=1.0,
                        edgecolor="#222222",
                        facecolor=rgba,
                    )
                )
                badge = col.badges[r_i][t] if col.badges is not None else None
                if badge:
                    ax.text(
                        t + 0.5,
                        r_i + 0.5,
                        badge,
                        ha="center",
                        va="center",
                        fontsize=9,
                        fontweight="bold",
                        color="white",
                        bbox={"boxstyle": "round,pad=0.12", "facecolor": "#b00020", "edgecolor": "none", "alpha": 0.88},
                    )

    fig.tight_layout(rect=(0, 0, 1, 0.89))
    return save_deterministic_svg(fig, out_path)
